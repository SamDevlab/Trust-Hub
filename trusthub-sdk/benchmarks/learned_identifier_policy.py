"""CP204: learn an auxiliary identifier filter from synthetic development data.

Cross-fit by corpus A/B/C, exclude all 40 matched-reference documents.
Train on numeric features, not raw tokens, names or identifiers. Keep the
base resolver frozen. D is a reused diagnostic, not an independent holdout.
"""
import argparse
import json
import re
import socket
from collections import Counter
from pathlib import Path

import numpy as np

from compact_electra_complement import ElectraEvidence, Replay
from defensive_resolver_eval import block, evaluate
from lab_defensive_metrics import redaction_metrics
from local_compact_names import REFERENCE, load
from trusthub.vault import PatternResolver, SemanticTokenizer, TokenVault
from trusthub.vault.local_compact_names import LocalCompactNameResolver
from trusthub.vault.resolvers import Finding

CONTEXT = tuple(re.compile(p,re.I) for p in (
    r"\b(?:account|routing|iban|swift|bank|card|cvv|cvc|expiry|pin)\b",
    r"\b(?:passport|license|licence|government|tax|social security|ssn|id|identifier)\b",
    r"\b(?:patient|medical|health|insurance|claim|case|policy|record|member)\b",
    r"\b(?:customer|employee|badge|registration|credential|reference)\b",
    r"\b(?:born|birth|birthday|dob)\b",
    r"\b(?:address|street|avenue|road|postal|zip)\b",
    r"\b(?:phone|telephone|email|password|secret|key|token)\b",
    r"\b(?:order|invoice|quantity|price|total|version|meeting|schedule|delivery)\b",
))
KINDS=("NUMBER","DATE","CARDINFO","ACCOUNT","ROUTING","CARD","CUSTOMERID",
       "GOVID","HEALTHID","MRN","SSN","TAXID","OTHERID","PHONE","EMAIL",
       "IP","BIC","SECRET","ADDRESS","DOB")
THRESHOLDS=(1.1,.95,.90,.80,.70,.60,.50)
BASE=1.1


def overlaps(a,b,x,y):
    return max(0,min(b,y)-max(a,x))


def proposals(text,original,patterns,strict,evidence):
    # Do not replace or trim any original finding.
    occupied=list(original)+list(patterns)
    candidates={}
    for f in strict:
        if f.kind in KINDS:
            candidates.setdefault((f.start,f.end,f.kind),[1.,0.])[0]=1.
    for conf,a,b,kind in evidence:
        if kind in KINDS:
            item=candidates.setdefault((a,b,kind),[0.,0.])
            item[1]=max(item[1],conf)
    out=[]
    for (a,b,kind),(rule,conf) in candidates.items():
        if not 0<=a<b<=len(text) or any(overlaps(a,b,f.start,f.end) for f in occupied):
            continue
        value=text[a:b]
        n=sum(not c.isspace() for c in value)
        if not n or not any(c.isalnum() for c in value):
            continue
        # Use coarse shape, confidence and generic semantic categories only.
        left=re.split(r"[\n;!?]",text[max(0,a-60):a])[-1]
        right=re.split(r"[\n;!?]",text[b:b+30])[0]
        agree=max((p*overlaps(a,b,x,y)/(b-a) for p,x,y,k in evidence if k in KINDS),default=0.)
        features=[rule,conf,agree,min(n,64)/64,
            sum(c.isdigit() for c in value)/n,
            sum(c.isalpha() for c in value)/n,
            sum(c.isupper() for c in value)/n,
            sum(not c.isalnum() and not c.isspace() for c in value)/n,
            float(":" in left[-5:]),float("=" in left[-5:]),
            float(a==0 or not text[a-1].isalnum()),
            float(b==len(text) or not text[b].isalnum())]
        features.extend(float(kind==k) for k in KINDS)
        features.extend(float(p.search(left) is not None) for p in CONTEXT)
        features.extend(float(p.search(right) is not None) for p in CONTEXT)
        out.append((a,b,kind,features))
    return out


def gold_mask(doc):
    text=doc["text"]
    gold=bytearray(len(text))
    for item in doc["sensitive"]:
        if not item["value"]:
            raise ValueError("Empty annotation")
        for m in re.finditer(re.escape(item["value"]),text):
            a,b=m.span()
            gold[a:b]=bytes([1])*(b-a)
    return gold


def build_view(doc,compact,electra):
    text=doc["text"]
    original=list(compact.find(text))
    patterns=list(PatternResolver().find(text))
    strict=list(PatternResolver(strict=True).find(text))
    return original,proposals(text,original,patterns,strict,electra.proposals(text))


def fit(docs,views):
    rows=[]
    labels=[]
    for doc,(_,candidates) in zip(docs,views,strict=True):
        gold=gold_mask(doc)
        for a,b,kind,features in candidates:
            pos=[i for i in range(a,b) if not doc["text"][i].isspace()]
            rows.append(features)
            labels.append(float(sum(gold[i] for i in pos)/len(pos)>=.95))
    x=np.asarray(rows,dtype=np.float64)
    y=np.asarray(labels,dtype=np.float64)
    if len(x)<20 or len(set(labels))!=2:
        raise ValueError("Insufficient training candidates")
    mean=x.mean(axis=0)
    scale=np.maximum(x.std(axis=0),.1)
    z=(x-mean)/scale
    w=np.zeros(z.shape[1])
    bias=0.
    # Fixed regularized full-batch logistic regression; no reference tuning.
    for _ in range(600):
        p=1/(1+np.exp(-np.clip(z@w+bias,-40,40)))
        err=p-y
        w-=.05*(z.T@err/len(y)+.02*w)
        bias-=.05*err.mean()
    return (mean,scale,w,bias),{"examples":len(y),"positive":int(y.sum())}


def scored(view,model):
    original,candidates=view
    mean,scale,w,bias=model
    if not candidates:
        return original,[]
    z=(np.asarray([c[3] for c in candidates])-mean)/scale
    p=1/(1+np.exp(-np.clip(z@w+bias,-40,40)))
    return original,[(float(prob),a,b,k) for prob,(a,b,k,_) in zip(p,candidates,strict=True)]


def choose(view,threshold):
    original,candidates=view
    out=list(original)
    for p,a,b,k in sorted(candidates,key=lambda c:(-c[0],c[1],c[2],c[3])):
        if p<threshold or any(overlaps(a,b,f.start,f.end) for f in out):
            continue
        out.append(Finding(a,b,k,"local-learned-identifier"))
    return out


def audit(docs,views,threshold,baseline=None):
    total=Counter()
    masks=[]
    for i,(doc,view) in enumerate(zip(docs,views,strict=True)):
        text=doc["text"]
        vault=TokenVault()
        output=SemanticTokenizer(vault,[PatternResolver(),Replay(choose(view,threshold))]).tokenize(text)
        row=redaction_metrics(doc,text,output,vault)
        total.update({k:v for k,v in row.items() if type(v) is int})
        mask=row["_redaction_mask"]
        masks.append(mask)
        total["changed_clean_documents"]+=int(not doc["sensitive"] and output!=text)
        if baseline is not None:
            for g,old,new,ch in zip(gold_mask(doc),baseline[i],mask,text,strict=True):
                if ch.isspace():
                    continue
                total["lost_gold"]+=int(bool(g and old and not new))
                total["added_gold"]+=int(bool(g and new and not old))
                total["added_ordinary"]+=int(bool(not g and new and not old))
    m=dict(total)
    n=m.get("added_gold",0)+m.get("added_ordinary",0)
    m["incremental_precision"]=m.get("added_gold",0)/n if n else 1.0
    return m,masks


def eligible(m,b):
    return (m.get("lost_gold",0)==0 and m["official_hidden"]>=b["official_hidden"]
            and m["fully_hidden_values"]>=b["fully_hidden_values"]
            and m["incremental_precision"]>=.85
            and m["changed_clean_documents"]<=b["changed_clean_documents"])


class Learned:
    name="local-learned-identifier"
    def __init__(self,compact,electra,model,threshold):
        self.compact,self.electra,self.model,self.threshold=compact,electra,model,threshold
    def find(self,text):
        return choose(scored(build_view({"text":text},self.compact,self.electra),self.model),
                      self.threshold)
    def classify_fields(self,paths):
        return {}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("compact",type=Path)
    p.add_argument("electra",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    corpora=[load(k) for k in "abcd"]
    docs=sum(corpora,[])
    exclude={r[0] for r in REFERENCE}
    groups=[]
    offset=0
    for corpus in corpora:
        groups.append([d for i,d in enumerate(corpus,offset) if i%100 not in exclude])
        offset+=len(corpus)
    if len(docs)!=400 or sum(map(len,groups[:3]))!=288 or len(groups[3])!=72:
        raise ValueError("Corpus mismatch")
    socket.socket.connect=socket.socket.connect_ex=socket.create_connection=socket.getaddrinfo=block
    compact=LocalCompactNameResolver(a.compact,threads=2)
    electra=ElectraEvidence(a.electra)
    views=[[build_view(d,compact,electra) for d in g] for g in groups]
    oof=[]
    fold_stats=[]
    for i in range(3):
        train=sum([groups[j] for j in range(3) if j!=i],[])
        train_views=sum([views[j] for j in range(3) if j!=i],[])
        model,stats=fit(train,train_views)
        fold_stats.append(stats)
        oof.extend(scored(v,model) for v in views[i])
    train=sum(groups[:3],[])
    base,masks=audit(train,oof,BASE)
    rows=[]
    for t in THRESHOLDS:
        m,_=audit(train,oof,t,masks)
        ok=eligible(m,base)
        rows.append((t,m,ok))
        print(json.dumps({"cp204_oof":t,"metrics":m,"eligible":ok}),flush=True)
    t,m,_=min((r for r in rows if r[2]),key=lambda r:(
        -r[1]["fully_hidden_values"],-r[1]["official_hidden"],
        r[1]["extra_nonspace_chars"],r[1]["extra_values"],r[0]!=BASE))
    model,fit_stats=fit(train,sum(views[:3],[]))
    diagnostic=[scored(v,model) for v in views[3]]
    db,dm=audit(groups[3],diagnostic,BASE)
    ds,_=audit(groups[3],diagnostic,t,dm)
    report={"cp204_selection":t,"oof_base":base,"oof_selected":m,"folds":fold_stats,
        "fit":fit_stats,"diagnostic_base":db,"diagnostic_selected":ds,
        "diagnostic_gate":eligible(ds,db),"paired_excluded":40,"automatic_promotion":False}
    print(json.dumps(report),flush=True)
    a.out.write_text(json.dumps({"selection":report}),encoding="utf-8")
    if t==BASE or not eligible(ds,db):
        return
    candidate=Learned(compact,electra,model,t)
    reports=[]
    for scope,subset in (("paired-development",docs[3::10]),("all-development",docs)):
        result=evaluate(subset,candidate,scope,"learned-identifier",rules=PatternResolver())
        result["threshold"]=t
        reports.append(result)
        print(json.dumps(result),flush=True)
        a.out.write_text(json.dumps({"selection":report,"reports":reports}),encoding="utf-8")
    # Numeric weights only; no corpus text or training examples serialized.
    a.out.with_name("cp204-weights.json").write_text(json.dumps({
        "mean":model[0].tolist(),"scale":model[1].tolist(),"weights":model[2].tolist(),
        "bias":float(model[3]),"threshold":t}),encoding="utf-8")


if __name__=="__main__":
    main()
