"""CP213: cross-corpus contextual ranking of existing PII candidates.

Local synthetic training only. Reference documents are excluded from
training, model selection and reused D diagnostics. No text, raw feature
tokens, candidate labels or trained weights are persisted. Not a production
model. The original GLiNER and default rules remain frozen.
"""
import argparse
import hashlib
import json
import re
import socket
from collections import Counter
from pathlib import Path

import numpy as np

from compact_electra_complement import ElectraEvidence, Replay
from defensive_resolver_eval import block, evaluate
from lab_defensive_metrics import _redaction_mask, redaction_metrics
from learned_identifier_policy import CONTEXT, gold_mask
from local_compact_names import REFERENCE, load
from semantic_rule_corroboration import TYPED, view, intersection
from trusthub.vault import PatternResolver, SemanticTokenizer, TokenVault
from trusthub.vault.local_onnx_names import LocalONNXNameResolver
from trusthub.vault.resolvers import Finding

DIM=2048
REGULARIZATIONS=(.02,.08)
THRESHOLDS=(.95,.90,.80,.70,.60,.50,.40,.30,.20)
WORD=re.compile(r"[A-Za-z]+|\d+|[^\w\s]")
KINDS=tuple(sorted(TYPED|{"NUMBER","DATE"}))


def hashed(x,key):
    n=int.from_bytes(hashlib.blake2b(key.encode(),digest_size=8).digest(),"little")
    x[n%DIM]+=1 if n>>63 else -1


def tokens(text):
    return ["<num>" if t.isdigit() else t.lower() for t in WORD.findall(text)]


def context_features(text,a,b):
    # Keep only nearby words and punctuation; no literal candidate value.
    left=tokens(re.split(r"[\n;!?]",text[max(0,a-100):a])[-1])[-10:]
    right=tokens(re.split(r"[\n;!?]",text[b:b+70])[0])[:8]
    x=np.zeros(DIM)
    for side,words in (("L",left[::-1]),("R",right)):
        for i,w in enumerate(words):
            hashed(x,f"{side}:bag:{w}")
            if i<4:
                hashed(x,f"{side}:{i}:{w}")
            if i+1<len(words):
                hashed(x,f"{side}:pair:{w}:{words[i+1]}")
    return x


def tokenize(text,rules,names):
    vault=TokenVault()
    output=SemanticTokenizer(vault,[Replay(rules),Replay(names)]).tokenize(text)
    return output,vault


def build(text,g,e):
    rules,names,extra,evidence=view(text,g,e)
    output,vault=tokenize(text,rules,names)
    mask=_redaction_mask(text,output,vault)
    entries={}
    for f in extra:
        entries[(f.start,f.end,f.kind)]=(f,1.,0.)
    for p,a,b,k in evidence:
        if k not in TYPED or not 0<=a<b<=len(text):
            continue
        key=(a,b,k)
        f,r,c=entries.get(key,(Finding(a,b,k,"local-context-filter"),0.,0.))
        entries[key]=(f,r,max(c,p))
    candidates=[]
    for f,rule,conf in entries.values():
        a,b=f.start,f.end
        if not 0<=a<b<=len(text):
            raise ValueError("Invalid offsets")
        pos=[i for i in range(a,b) if not text[i].isspace()]
        fresh=[i for i in pos if not mask[i]]
        if not fresh:
            continue
        n=len(pos)
        left=text[max(0,a-60):a]
        right=text[b:b+40]
        value=text[a:b]
        agree=max((p*intersection(a,b,x,y)/(b-a) for p,x,y,k in evidence if k in TYPED),default=0.)
        dense=[rule,conf,agree,min(n,64)/64,len(fresh)/n,
            sum(c.isdigit() for c in value)/n,
            sum(c.isalpha() for c in value)/n,
            sum(c.isupper() for c in value)/n,
            sum(not c.isalnum() and not c.isspace() for c in value)/n,
            float(":" in left[-6:]),float("=" in left[-6:]),
            float(a==0 or not text[a-1].isalnum()),
            float(b==len(text) or not text[b].isalnum())]
        dense.extend(float(f.kind==k) for k in KINDS)
        dense.extend(float(p.search(left) is not None) for p in CONTEXT)
        dense.extend(float(p.search(right) is not None) for p in CONTEXT)
        x=context_features(text,a,b)
        hashed(x,"rule:"+f.rule)
        candidates.append((f,fresh,np.concatenate((np.asarray(dense),x))))
    return rules,names,extra,candidates


def fit(docs,views,reg):
    x=[]; y=[]
    for doc,v in zip(docs,views,strict=True):
        gold=gold_mask(doc)
        for _,fresh,features in v[3]:
            x.append(features)
            y.append(sum(gold[i] for i in fresh)/len(fresh)>=.95)
    z=np.asarray(x,dtype=np.float64)
    y=np.asarray(y,dtype=np.float64)
    if len(y)<20 or len(set(y))!=2:
        raise ValueError("Insufficient training labels")
    mean=z.mean(axis=0)
    scale=np.maximum(z.std(axis=0),.35)
    z=np.clip((z-mean)/scale,-8,8)
    w=np.zeros(z.shape[1]); bias=0.
    for _ in range(450):
        p=1/(1+np.exp(-np.clip(z@w+bias,-40,40)))
        err=p-y
        w-=.04*(z.T@err/len(y)+reg*w)
        bias-=.04*err.mean()
    return (mean,scale,w,bias),{"examples":len(y),"positive":int(y.sum())}


def scored(v,model):
    rules,names,extra,candidates=v
    if not candidates:
        return rules,names,extra,[]
    mean,scale,w,bias=model
    z=np.clip((np.asarray([r[2] for r in candidates])-mean)/scale,-8,8)
    p=1/(1+np.exp(-np.clip(z@w+bias,-40,40)))
    return rules,names,extra,[(float(prob),r[0]) for prob,r in zip(p,candidates,strict=True)]


def choose(v,threshold):
    rules,names,extra,candidates=v
    if threshold=="strict":
        return rules+extra,names
    if threshold=="base":
        return rules,names
    return rules+[f for prob,f in candidates if prob>=threshold],names


def audit(docs,views,t,baseline=None):
    total=Counter(); masks=[]
    for i,(doc,v) in enumerate(zip(docs,views,strict=True)):
        text=doc["text"]
        rules,names=choose(v,t)
        output,vault=tokenize(text,rules,names)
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
    m["incremental_precision"]=m.get("added_gold",0)/n if n else 1.
    return m,masks


def eligible(m,b,s):
    # Development research gate only: at least 95% official coverage,
    # no lost baseline gold, fewer extras than strict and >=70% precision
    # on new characters. This does not replace the actual Qwen comparison.
    return (m["official_hidden"]>=.95*m["official_total"]
            and m["fully_hidden_values"]>=b["fully_hidden_values"]
            and m.get("lost_gold",0)==0
            and m["extra_values"]<s["extra_values"]
            and m["extra_nonspace_chars"]<=s["extra_nonspace_chars"]
            and m["incremental_precision"]>=.70
            and m["changed_clean_documents"]<=s["changed_clean_documents"])


class Contextual:
    name="local-contextual-candidate"
    def __init__(self,g,e,model,t):
        self.g,self.e,self.model,self.t=g,e,model,t
    def find(self,text):
        rules,names=choose(scored(build(text,self.g,self.e),self.model),self.t)
        return rules+names
    def classify_fields(self,paths):
        return {}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("gliner",type=Path)
    p.add_argument("electra",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    corpora=[load(k) for k in "abcd"]
    docs=sum(corpora,[])
    exclude={r[0] for r in REFERENCE}
    groups=[]; offset=0
    for corpus in corpora:
        groups.append([d for i,d in enumerate(corpus,offset) if i%100 not in exclude])
        offset+=len(corpus)
    if len(docs)!=400 or sum(map(len,groups[:3]))!=288 or len(groups[3])!=72:
        raise ValueError("Corpus mismatch")
    assert np.array_equal(context_features("hello 123 world",6,9),context_features("hello 999 world",6,9))
    socket.socket.connect=socket.socket.connect_ex=socket.create_connection=socket.getaddrinfo=block
    g=LocalONNXNameResolver(a.gliner,threads=2)
    e=ElectraEvidence(a.electra)
    views=[[build(d["text"],g,e) for d in group] for group in groups[:3]]
    train=sum(groups[:3],[])
    train_views=sum(views,[])
    rows=[]; fold_stats=[]
    for reg in REGULARIZATIONS:
        oof=[]
        for i in range(3):
            model,stats=fit(sum([groups[j] for j in range(3) if j!=i],[]),
                            sum([views[j] for j in range(3) if j!=i],[]),reg)
            fold_stats.append({"reg":reg,"fold":i,**stats})
            oof.extend(scored(v,model) for v in views[i])
        base,bm=audit(train,oof,"base")
        strict,_=audit(train,oof,"strict",bm)
        for t in THRESHOLDS:
            m,_=audit(train,oof,t,bm)
            ok=eligible(m,base,strict)
            rows.append((reg,t,m,ok))
            print(json.dumps({"cp213_oof":[reg,t],"metrics":m,"eligible":ok}),flush=True)
    possible=[r for r in rows if r[3]]
    report={"cp213_selection":None,"train_base":base,"train_strict":strict,
            "folds":fold_stats,"paired_excluded":40,"automatic_promotion":False}
    if not possible:
        print(json.dumps(report),flush=True)
        a.out.write_text(json.dumps({"selection":report,"rows":rows}),encoding="utf-8")
        return
    reg,t,m,_=min(possible,key=lambda r:(r[2]["extra_values"],r[2]["extra_nonspace_chars"],
                                         -r[2]["fully_hidden_values"],r[0],r[1]))
    model,stats=fit(train,train_views,reg)
    dv=[scored(build(d["text"],g,e),model) for d in groups[3]]
    db,dm=audit(groups[3],dv,"base")
    ds,_=audit(groups[3],dv,"strict",dm)
    selected,_=audit(groups[3],dv,t,dm)
    report.update(cp213_selection=[reg,t],train_selected=m,fit=stats,
                  diagnostic_base=db,diagnostic_strict=ds,diagnostic_selected=selected,
                  diagnostic_gate=eligible(selected,db,ds))
    print(json.dumps(report),flush=True)
    a.out.write_text(json.dumps({"selection":report,"rows":rows}),encoding="utf-8")
    if not report["diagnostic_gate"]:
        return
    resolver=Contextual(g,e,model,t)
    reports=[]
    for scope,subset in (("paired-development",docs[3::10]),("all-development",docs)):
        row=evaluate(subset,resolver,scope,"contextual-candidate",rules=Replay([]))
        reports.append(row)
        print(json.dumps(row),flush=True)
        a.out.write_text(json.dumps({"selection":report,"rows":rows,"reports":reports}),encoding="utf-8")


if __name__=="__main__":
    main()
