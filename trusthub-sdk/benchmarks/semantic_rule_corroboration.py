"""CP211: semantic corroboration of generic redaction candidates.

Frozen local classifiers; no generated attack strings, corpus-specific
exceptions or reference-set fitting. Only synthetic A-C is used for
selection, excluding the fixed 40. D is a reused diagnostic.
"""
import argparse
import json
import re
import socket
from collections import Counter
from pathlib import Path

from compact_electra_complement import ElectraEvidence, Replay
from defensive_resolver_eval import block, evaluate
from lab_defensive_metrics import redaction_metrics
from learned_identifier_policy import gold_mask, CONTEXT
from local_compact_names import REFERENCE, load
from trusthub.vault import PatternResolver, SemanticTokenizer, TokenVault
from trusthub.vault.local_onnx_names import LocalONNXNameResolver
from trusthub.vault.resolvers import Finding

TYPED={"ACCOUNT","ROUTING","CARD","CARDINFO","CUSTOMERID","GOVID",
       "HEALTHID","MRN","SSN","TAXID","OTHERID","PHONE","EMAIL","IP",
       "BIC","SECRET","ADDRESS","DOB"}
CONFIGS=(("default",1.),("strict",0.))+tuple(
    (mode,threshold) for mode in ("evidence","typed-union","context-evidence")
    for threshold in (.95,.85,.75,.65))
BASE=CONFIGS[0]
STRICT=CONFIGS[1]


def intersection(a,b,x,y):
    return max(0,min(b,y)-max(a,x))


def context(text,a):
    left=re.split(r"[\n;!?]",text[max(0,a-56):a])[-1]
    private=any(p.search(left) for p in CONTEXT[:-1])
    public=bool(CONTEXT[-1].search(left))
    return private and not public


def view(text,gliner,electra):
    default=list(PatternResolver().find(text))
    strict=list(PatternResolver(strict=True).find(text))
    names=list(gliner.find(text))
    extra=[f for f in strict if f not in default]
    evidence=electra.proposals(text)
    return default,names,extra,evidence


def choose(text,v,config):
    default,names,extra,evidence=v
    mode,threshold=config
    if config==BASE:
        return default,names
    if config==STRICT:
        return default+extra,names
    rules=list(default)
    for f in extra:
        # A specific typed proposal can corroborate a broader rule span,
        # but must explain most of that span, not merely touch it.
        supported=any(p>=threshold and k in TYPED
            and intersection(f.start,f.end,a,b)>=.8*(f.end-f.start)
            for p,a,b,k in evidence)
        if supported or (mode=="context-evidence" and context(text,f.start)):
            rules.append(f)
    out=list(names)
    if mode=="typed-union":
        for p,a,b,k in sorted(evidence,key=lambda e:(-e[0],e[1],e[2],e[3])):
            if p<threshold or k not in TYPED or not 0<=a<b<=len(text):
                continue
            if not any(c.isalnum() for c in text[a:b]):
                continue
            if any(intersection(a,b,f.start,f.end) for f in rules+out):
                continue
            out.append(Finding(a,b,k,"lab-corroborated-typed"))
    return rules,out


def audit(docs,views,config,baseline=None):
    totals=Counter()
    masks=[]
    for i,(doc,v) in enumerate(zip(docs,views,strict=True)):
        text=doc["text"]
        rules,names=choose(text,v,config)
        vault=TokenVault()
        output=SemanticTokenizer(vault,[Replay(rules),Replay(names)]).tokenize(text)
        row=redaction_metrics(doc,text,output,vault)
        totals.update({k:v for k,v in row.items() if type(v) is int})
        mask=row["_redaction_mask"]
        masks.append(mask)
        totals["changed_clean_documents"]+=int(not doc["sensitive"] and output!=text)
        if baseline is not None:
            for g,old,new,ch in zip(gold_mask(doc),baseline[i],mask,text,strict=True):
                if ch.isspace():
                    continue
                totals["lost_gold"]+=int(bool(g and old and not new))
                totals["added_gold"]+=int(bool(g and new and not old))
                totals["added_ordinary"]+=int(bool(not g and new and not old))
    m=dict(totals)
    n=m.get("added_gold",0)+m.get("added_ordinary",0)
    m["incremental_precision"]=m.get("added_gold",0)/n if n else 1.
    return m,masks


def gate(m,b,s):
    return (m["official_hidden"]>=.95*m["official_total"]
            and m["fully_hidden_values"]>=b["fully_hidden_values"]
            and m.get("lost_gold",0)==0
            and m["extra_values"]<s["extra_values"]
            and m["extra_nonspace_chars"]<=s["extra_nonspace_chars"]
            and m["changed_clean_documents"]<=s["changed_clean_documents"])


class Detector:
    name="lab-semantic-corroboration"
    def __init__(self,g,e,c):
        self.g,self.e,self.c=g,e,c
    def find(self,text):
        rules,names=choose(text,view(text,self.g,self.e),self.c)
        return rules+names
    def classify_fields(self,paths):
        return {}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("gliner",type=Path)
    p.add_argument("electra",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    docs=load("abcd")
    exclude={r[0] for r in REFERENCE}
    train=[d for i,d in enumerate(docs[:320]) if i%100 not in exclude]
    diag=[d for i,d in enumerate(docs[320:],320) if i%100 not in exclude]
    if len(docs)!=400 or len(train)!=288 or len(diag)!=72:
        raise ValueError("Corpus mismatch")
    socket.socket.connect=socket.socket.connect_ex=socket.create_connection=socket.getaddrinfo=block
    g=LocalONNXNameResolver(a.gliner,threads=2)
    e=ElectraEvidence(a.electra)
    v=[view(d["text"],g,e) for d in train]
    base,bm=audit(train,v,BASE)
    strict,_=audit(train,v,STRICT,bm)
    rows=[]
    for config in CONFIGS:
        m,_=audit(train,v,config,bm)
        ok=gate(m,base,strict)
        rows.append((config,m,ok))
        print(json.dumps({"cp211_train":list(config),"metrics":m,"eligible":ok}),flush=True)
    possible=[r for r in rows if r[2]]
    report={"cp211_selection":None,"train_base":base,"train_strict":strict,
            "configurations":len(CONFIGS),"automatic_promotion":False}
    if not possible:
        print(json.dumps(report),flush=True)
        a.out.write_text(json.dumps({"selection":report,"rows":rows}),encoding="utf-8")
        return
    config,m,_=min(possible,key=lambda r:(r[1]["extra_values"],r[1]["extra_nonspace_chars"],
                        -r[1]["fully_hidden_values"],-r[1]["official_hidden"],r[0]))
    del v
    dv=[view(d["text"],g,e) for d in diag]
    db,dm=audit(diag,dv,BASE)
    ds,_=audit(diag,dv,STRICT,dm)
    selected,_=audit(diag,dv,config,dm)
    report.update(cp211_selection=list(config),train_selected=m,diagnostic_base=db,
        diagnostic_strict=ds,diagnostic_selected=selected,diagnostic_gate=gate(selected,db,ds))
    print(json.dumps(report),flush=True)
    a.out.write_text(json.dumps({"selection":report,"rows":rows}),encoding="utf-8")
    if not report["diagnostic_gate"]:
        return
    results=[]
    detector=Detector(g,e,config)
    empty=Replay([])
    for scope,subset in (("paired-development",docs[3::10]),("all-development",docs)):
        row=evaluate(subset,detector,scope,"semantic-corroboration",rules=empty)
        row["config"]=list(config)
        results.append(row)
        print(json.dumps(row),flush=True)
        a.out.write_text(json.dumps({"selection":report,"rows":rows,"reports":results}),encoding="utf-8")


if __name__=="__main__":
    main()
