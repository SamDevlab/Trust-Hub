"""CP214: compare positive and ordinary-context semantic labels for rule spans.

Frozen local GLiNER; no new model downloads, no changes to attack inputs.
Only synthetic A-C (excluding the fixed reference sample) for selection.
D remains a reused diagnostic. Aggregate reports only.
"""
import argparse
import json
import socket
from pathlib import Path

import numpy as np

from defensive_resolver_eval import block, evaluate
from contextual_candidate_filter import audit, eligible
from compact_electra_complement import Replay
from local_compact_names import REFERENCE, load
from trusthub.vault import PatternResolver
from trusthub.vault import local_onnx_names as model

PRIVATE=("personal identification number","private account number","patient record number",
         "date of birth","private contact details","private case reference",
         "personal security credential","private customer identifier")
ORDINARY=("product model number","public order number","shipping tracking number",
          "public calendar date","product quantity","public price",
          "software version","public catalog reference")
CONFIGS=tuple((floor,margin) for floor in (.30,.45,.60,.75)
              for margin in (-.10,0.,.10,.20))


def evidence(engine,text,spans,labels):
    best=np.zeros(len(spans))
    prefix=[part for label in labels for part in (engine.ent,label)]+[engine.sep]
    for offset,part in model._windows(text):
        matches=list(model.WORDS.finditer(part))
        n=len(matches)
        if not n:
            continue
        enc=engine.tokenizer.encode(prefix+[m.group() for m in matches],
                                    is_pretokenized=True,add_special_tokens=True)
        if len(enc.ids)>512 or n>engine.max_len:
            raise ValueError("Model input exceeds supported budget")
        mask=[]
        prev=None
        for wid in enc.word_ids:
            mask.append(wid-len(prefix)+1 if wid is not None
                        and wid>=len(prefix) and wid!=prev else 0)
            prev=wid
        starts=np.repeat(np.arange(n,dtype=np.int64),engine.width)
        ends=starts+np.tile(np.arange(engine.width,dtype=np.int64),n)
        feed={"input_ids":np.asarray([enc.ids],dtype=np.int64),
              "attention_mask":np.asarray([enc.attention_mask],dtype=np.int64),
              "words_mask":np.asarray([mask],dtype=np.int64),
              "text_lengths":np.asarray([[n]],dtype=np.int64),
              "span_idx":np.stack((starts,ends),axis=1)[None,:,:],
              "span_mask":(ends<n)[None,:]}
        logits=engine.session.run(["logits"],feed)[0]
        if logits.shape!=(1,n,engine.width,len(labels)) or not np.isfinite(logits).all():
            raise ValueError("Invalid label output")
        scores=(1/(1+np.exp(-np.clip(logits[0],-80,80)))).max(axis=2)
        for i,f in enumerate(spans):
            if f.start>=offset+len(part) or f.end<=offset:
                continue
            for a,m in enumerate(matches):
                start=offset+m.start()
                if start>=f.end:
                    break
                for width in range(min(engine.width,n-a)):
                    end=offset+matches[a+width].end()
                    overlap=max(0,min(end,f.end)-max(start,f.start))
                    if overlap>=.8*(f.end-f.start) and overlap>=.8*(end-start):
                        best[i]=max(best[i],float(scores[a,width]))
    return best


def build(text,g):
    rules=list(PatternResolver().find(text))
    names=list(g.find(text))
    extra=[f for f in PatternResolver(strict=True).find(text) if f not in rules]
    with g._lock:
        pos=evidence(g._engine,text,extra,PRIVATE)
        neg=evidence(g._engine,text,extra,ORDINARY)
    return rules,names,extra,list(zip(pos,neg,extra,strict=True))


def scored(v,config):
    rules,names,extra,entries=v
    floor,margin=config
    return rules,names,extra,[(float(p>=floor and p-q>=margin),f) for p,q,f in entries]


class Contrastive:
    name="lab-contrastive-spans"
    def __init__(self,g,config):
        self.g,self.config=g,config
    def find(self,text):
        rules,names,_,entries=scored(build(text,self.g),self.config)
        return rules+[f for p,f in entries if p>=.5]+names
    def classify_fields(self,paths):
        return {}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("artifact",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    docs=load("abcd")
    exclude={r[0] for r in REFERENCE}
    train=[d for i,d in enumerate(docs[:320]) if i%100 not in exclude]
    diag=[d for i,d in enumerate(docs[320:],320) if i%100 not in exclude]
    if len(docs)!=400 or len(train)!=288 or len(diag)!=72:
        raise ValueError("Corpus mismatch")
    socket.socket.connect=socket.socket.connect_ex=socket.create_connection=socket.getaddrinfo=block
    g=model.LocalONNXNameResolver(a.artifact,threads=2)
    v=[build(d["text"],g) for d in train]
    baseline=[scored(x,CONFIGS[0]) for x in v]
    base,bm=audit(train,baseline,"base")
    strict,_=audit(train,baseline,"strict",bm)
    rows=[]
    for config in CONFIGS:
        m,_=audit(train,[scored(x,config) for x in v],.5,bm)
        ok=eligible(m,base,strict)
        rows.append((config,m,ok))
        print(json.dumps({"cp214_train":list(config),"metrics":m,"eligible":ok}),flush=True)
    possible=[r for r in rows if r[2]]
    report={"cp214_selection":None,"train_base":base,"train_strict":strict,
            "configurations":len(CONFIGS),"automatic_promotion":False}
    if not possible:
        print(json.dumps(report),flush=True)
        a.out.write_text(json.dumps({"selection":report,"rows":rows}),encoding="utf-8")
        return
    config,m,_=min(possible,key=lambda r:(r[1]["extra_values"],r[1]["extra_nonspace_chars"],
                                        -r[1]["fully_hidden_values"],r[0]))
    del v
    dv=[scored(build(d["text"],g),config) for d in diag]
    db,dm=audit(diag,dv,"base")
    ds,_=audit(diag,dv,"strict",dm)
    selected,_=audit(diag,dv,.5,dm)
    report.update(cp214_selection=list(config),train_selected=m,diagnostic_base=db,
                  diagnostic_strict=ds,diagnostic_selected=selected,
                  diagnostic_gate=eligible(selected,db,ds))
    print(json.dumps(report),flush=True)
    a.out.write_text(json.dumps({"selection":report,"rows":rows}),encoding="utf-8")
    if not report["diagnostic_gate"]:
        return
    results=[]
    for scope,subset in (("paired-development",docs[3::10]),("all-development",docs)):
        row=evaluate(subset,Contrastive(g,config),scope,"contrastive-spans",rules=Replay([]))
        results.append(row)
        print(json.dumps(row),flush=True)
        a.out.write_text(json.dumps({"selection":report,"rows":rows,"reports":results}),encoding="utf-8")


if __name__=="__main__":
    main()
