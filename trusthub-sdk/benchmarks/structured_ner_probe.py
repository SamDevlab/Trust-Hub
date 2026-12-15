"""CP184: structured BIO decoding for compact NER.
Development A-C; D diagnostic only. No E. No external inference.
Cache logits for calibration only; fresh inference for final timings.
"""
import argparse
import json
import socket
import statistics
import time
from collections import Counter
from pathlib import Path

import numpy as np

from compact_calibration_probe import Compact, blocked
from local_onnx_names import coverage
from trusthub.vault import (
    AMOUNT_PATTERNS, DEFAULT_PATTERNS, PatternResolver, SemanticTokenizer, TokenVault,
)
from trusthub.vault.local_onnx_names import _windows
from trusthub.vault.resolvers import Finding
from trusthub.vault.tokens import TOKEN

# O, B-PERSON, I-PERSON, B-ORG, I-ORG.
LABELS = ("O","B-PERSON","I-PERSON","B-ORGANIZATION","I-ORGANIZATION")
KINDS = {1:"PERSON",2:"PERSON",3:"ORG",4:"ORG"}
# mode, start bias, continuation bias, start penalty
GRID = [(mode,b,c,p) for mode in ("token","word")
        for b,c,p in ((0,0,0),(1,1,0),(2,2,0),(3,3,0),(4,4,0),
                      (0,2,0),(0,4,0),(1,3,0),(1,4,0),(2,4,0),
                      (2,5,0),(3,5,0),(4,5,1),(4,5,2),
                      (3,6,1),(2,6,1),(4,6,2))]


class Structured(Compact):
    def __init__(self,root,variant,threads):
        super().__init__(root,variant,threads)
        rev={label:i for i,label in self.labels.items()}
        self.ids=[rev[x] for x in LABELS[1:]]
        self.other=[i for i in self.labels if i not in self.ids]
        if not self.other:
            raise ValueError("Missing non-target labels")

    def infer(self,text):
        chunks=[]
        for offset,chunk in _windows(text):
            enc=self.tok.encode(chunk,add_special_tokens=True)
            if len(enc.ids)>self.limit:
                raise ValueError("Token budget exceeded")
            values={"input_ids":enc.ids,"attention_mask":enc.attention_mask,
                    "token_type_ids":enc.type_ids}
            feed={k:np.array([values[k]],dtype=np.int64) for k in self.inputs}
            logits=self.sess.run(["logits"],feed)[0]
            if logits.shape!=(1,len(enc.ids),len(self.labels)) or not np.isfinite(logits).all():
                raise ValueError("Invalid logits")
            rows=[]
            for i,((a,b),special,wid) in enumerate(zip(
                    enc.offsets,enc.special_tokens_mask,enc.word_ids,strict=True)):
                if special or a==b:
                    continue
                if not 0<=a<b<=len(chunk):
                    raise ValueError("Invalid offset")
                raw=logits[0,i]
                emission=np.array([max(raw[self.other]),*raw[self.ids]],dtype=np.float64)
                rows.append((offset+a,offset+b,wid,emission))
            if rows:
                chunks.append(rows)
        return chunks

    def find(self,text):
        return self.from_chunks(text,self.infer(text),self.config)

    def from_chunks(self,text,chunks,config):
        found=set()
        for rows in chunks:
            for a,b,kind in decode(text,rows,config):
                found.add((a,b,kind))
        return [Finding(a,b,k,self.name) for a,b,k in sorted(found)]


def units(rows,mode):
    if mode=="token":
        return [(a,b,e) for a,b,_,e in rows]
    grouped=[]
    for a,b,w,e in rows:
        if grouped and w is not None and grouped[-1][2]==w and a<=grouped[-1][1]:
            old=grouped[-1]
            grouped[-1]=(old[0],max(old[1],b),w,old[3]+[e])
        else:
            grouped.append((a,b,w,[e]))
    out=[]
    for a,b,_,es in grouped:
        # B is evidence of a start at the first subtoken; later subtokens
        # may have I labels. Aggregate without rewarding extra wordpieces.
        first=es[0]
        tail=np.asarray(es[1:])
        if len(tail):
            e=first.copy()
            e[0]=np.mean([x[0] for x in es])
            for j in (1,3):
                evidence=np.maximum(tail[:,j],tail[:,j+1])
                e[j]=(first[j]+sum(evidence))/len(es)
                e[j+1]=(first[j+1]+sum(evidence))/len(es)
        else:
            e=first.copy()
        out.append((a,b,e))
    return out


def decode(text,rows,config):
    mode,bias,continuation,penalty=config
    seq=units(rows,mode)
    if not seq:
        return []
    # Start and continuation scores are independent. A legal BIO sequence
    # may start an entity only with B; I may follow same-category B or I.
    trans=np.zeros((5,5),dtype=np.float64)
    for j in (2,4):
        trans[:,j]=-np.inf
        trans[j-1,j]=trans[j,j]=0.0
    start=np.array([0.0,bias-penalty,-np.inf,bias-penalty,-np.inf])
    bias_vector=np.array([0,bias-penalty,continuation,bias-penalty,continuation])
    dp=seq[0][2]+start
    history=[]
    for i,(a,b,e) in enumerate(seq[1:],1):
        t=trans
        prev_end=seq[i-1][1]
        if a>prev_end and not text[prev_end:a].isspace():
            t=trans.copy()
            t[:,2]=t[:,4]=-np.inf
        scores=dp[:,None]+t
        prev=scores.argmax(axis=0)
        dp=scores[prev,np.arange(5)]+e+bias_vector
        history.append(prev)
    state=int(dp.argmax())
    states=[state]
    for prev in reversed(history):
        state=int(prev[state])
        states.append(state)
    states.reverse()
    current=None
    spans=[]
    for (a,b,_),s in zip(seq,states,strict=True):
        if s==0:
            if current:
                spans.append(current)
                current=None
        elif s in (2,4) and current and current[2]==KINDS[s]:
            current=(current[0],max(b,current[1]),current[2])
        else:
            if current:
                spans.append(current)
            current=(a,b,KINDS[s])
    if current:
        spans.append(current)
    return spans


class Replay:
    name="lab-structured"
    def __init__(self,findings):
        self.findings=findings
    def find(self,text):
        return self.findings
    def classify_fields(self,paths):
        return {}


def evaluate(detector,rules,docs,config,cache=None):
    totals=Counter()
    times=[]
    detector.config=config
    for i,doc in enumerate(docs):
        vault=TokenVault()
        start=time.perf_counter()
        resolver=detector if cache is None else Replay(
            detector.from_chunks(doc["text"],cache[i],config))
        output=SemanticTokenizer(vault,[rules,resolver]).tokenize(doc["text"])
        times.append((time.perf_counter()-start)*1000)
        row=coverage(doc,output,vault)
        visible=TOKEN.sub(" ",output)
        labels=[x["value"] for x in doc["sensitive"]]
        row["legacy_hidden"]=sum(x["value"] not in visible for x in doc["sensitive"]
                                  if x["kind"] in ("PERSON","ORG"))
        row["extra_values"]=sum(not any(v in x or x in v for x in labels)
                                   for _,v in vault.known_values())
        row["changed_clean_docs"]=int(not labels and output!=doc["text"])
        totals.update(row)
    return {"config":list(config),"documents":len(docs),"metrics":dict(totals),
            "mean_ms":statistics.mean(times) if cache is None else None,
            "p95_ms":statistics.quantiles(times,n=100)[94] if cache is None else None}


def load(sets):
    return [d for s in sets for d in json.loads(
        Path(f"benchmarks/corpus/set_{s}.json").read_text(
            encoding="utf-8").replace("<join>",""))]


def rates(row):
    m=row["metrics"]
    return (m["names_fully_hidden"]/m["names_total"],
            m["legacy_hidden"]/m["names_total"])


def main():
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--variant",choices=("fp32","int8"),required=True)
    p.add_argument("--threads",type=int,default=2)
    a=p.parse_args()
    socket.socket.connect=socket.socket.connect_ex=socket.create_connection=blocked
    detector=Structured(a.root,a.variant,a.threads)
    rules=PatternResolver(DEFAULT_PATTERNS+AMOUNT_PATTERNS,strict=True)
    train,check=load("abc"),load("d")
    if len(train)!=320 or len(check)!=80:
        raise ValueError("Corpus mismatch")
    detector.infer("A routine administrative message.")
    cache=[detector.infer(d["text"]) for d in train]
    results=[]
    for cfg in GRID:
        row=evaluate(detector,rules,train,cfg,cache)
        results.append(row)
        print(json.dumps({"structured_dev":a.variant,**row}),flush=True)
    feasible=[r for r in results if min(rates(r))>=0.95]
    # Select on A-C only. Prefer meeting reference's extra-value budget,
    # then minimizing extras among configurations reaching 95% full/legacy.
    selected=min(feasible,key=lambda r:(r["metrics"]["extra_values"],
        r["metrics"]["extra_nonspace_chars"],-rates(r)[0])) if feasible else min(
        results,key=lambda r:(-rates(r)[0],-rates(r)[1],r["metrics"]["extra_values"]))
    del cache
    dev=evaluate(detector,rules,train,tuple(selected["config"]))
    if dev["metrics"]!=selected["metrics"]:
        raise ValueError("Replay/inference mismatch")
    diagnostic=evaluate(detector,rules,check,tuple(selected["config"]))
    total=Counter(dev["metrics"])+Counter(diagnostic["metrics"])
    print(json.dumps({"structured_complete":True,"variant":a.variant,
        "dev":dev,"diagnostic":diagnostic,"total":dict(total),
        "dev_target_met":bool(feasible),"dev_extra_budget_met":dev["metrics"]["extra_values"]<=854,
        "diagnostic_target_met":min(rates(diagnostic))>=0.95,
        "automatic_promotion":False,"independent_validation":False}),flush=True)


if __name__=="__main__":
    main()
