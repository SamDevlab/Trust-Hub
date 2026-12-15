"""CP186: category-specific and length-regularized BIO decoding.

Select only on A-C. The fixed CP184 decoder is always eligible as the
fallback. A candidate may not expose any annotated nonspace character
that CP184 protected, even if its aggregate name score improves.
D is a previously seen diagnostic, not an independent holdout.
"""
import argparse
import json
import re
import socket
import statistics
import time
from collections import Counter
from pathlib import Path

import numpy as np

from compact_calibration_probe import blocked
from local_onnx_names import coverage
from structured_ner_probe import Structured, Replay, KINDS, units, load, decode
from trusthub.vault import (
    AMOUNT_PATTERNS, DEFAULT_PATTERNS, PatternResolver, SemanticTokenizer, TokenVault,
)
from trusthub.vault.resolvers import Finding
from trusthub.vault.tokens import TOKEN

# B-person, B-org, I-person, I-org, continuation length penalty.
BASE=(1.0,1.0,6.0,6.0,0.0)
GRID=[BASE]
for index, values in enumerate(((-1.0,0.0,2.0,3.0),
                               (-1.0,0.0,2.0,3.0),
                               (4.0,5.0,5.5,6.5,7.0),
                               (4.0,5.0,5.5,6.5,7.0),
                               (.05,.10,.15,.20,.30,.50))):
    for value in values:
        config=list(BASE)
        config[index]=value
        GRID.append(tuple(config))
for p,o in ((5.0,6.0),(6.0,5.0),(5.5,6.0),(6.0,5.5),(6.5,6.5)):
    for penalty in (.1,.25):
        GRID.append((1.0,1.0,p,o,penalty))
GRID=list(dict.fromkeys(GRID))


def regularized_decode(text,rows,config):
    bp,bo,ip,io,length_penalty=config
    seq=units(rows,"word")
    if not seq:
        return []
    trans=np.zeros((5,5),dtype=np.float64)
    for j in (2,4):
        trans[:,j]=-np.inf
        trans[j-1,j]=trans[j,j]=0.0
    dp=seq[0][2]+np.array([0,bp,-np.inf,bo,-np.inf])
    history=[]
    for i,(a,b,e) in enumerate(seq[1:],1):
        t=trans
        prev_end=seq[i-1][1]
        if a>prev_end and not text[prev_end:a].isspace():
            t=trans.copy()
            t[:,2]=t[:,4]=-np.inf
        # A soft regularizer, not a dictionary or a hard boundary rule.
        cost=length_penalty*max(0,sum(not ch.isspace() for ch in text[a:b])-3)
        scores=dp[:,None]+t
        prev=scores.argmax(axis=0)
        dp=scores[prev,np.arange(5)]+e+np.array([0,bp,ip-cost,bo,io-cost])
        history.append(prev)
    state=int(dp.argmax())
    states=[state]
    for prev in reversed(history):
        state=int(prev[state])
        states.append(state)
    states.reverse()
    spans=[]
    current=None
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


class Regularized(Structured):
    def from_chunks(self,text,chunks,config):
        found=set()
        for rows in chunks:
            spans=regularized_decode(text,rows,config)
            if config==BASE and spans!=decode(text,rows,("word",2,6,1)):
                raise ValueError("CP184 decoder parity failed")
            found.update(spans)
        return [Finding(a,b,k,self.name) for a,b,k in sorted(found)]


def mask_and_gold(doc,output,vault):
    text=doc["text"]
    mask=bytearray(len(text))
    pos=out=0
    for match in TOKEN.finditer(output):
        literal=output[out:match.start()]
        if text[pos:pos+len(literal)]!=literal:
            raise ValueError("Round-trip mismatch")
        pos+=len(literal)
        value=vault.value_of(match.group())
        if value is None:
            value=match.group()
        else:
            mask[pos:pos+len(value)]=bytes([1])*len(value)
        if text[pos:pos+len(value)]!=value:
            raise ValueError("Round-trip mismatch")
        pos+=len(value)
        out=match.end()
    if text[pos:]!=output[out:] or len(mask)!=len(text):
        raise ValueError("Round-trip mismatch")
    gold=bytearray(len(text))
    for item in doc["sensitive"]:
        if not item["value"]:
            raise ValueError("Empty annotation")
        for match in re.finditer(re.escape(item["value"]),text):
            a,b=match.span()
            gold[a:b]=bytes([1])*(b-a)
    return mask,gold


def evaluate(detector,rules,docs,config,cache=None,baseline=None):
    detector.config=config
    totals=Counter()
    times=[]
    masks=[]
    for i,doc in enumerate(docs):
        text=doc["text"]
        vault=TokenVault()
        start=time.perf_counter()
        resolver=detector if cache is None else Replay(
            detector.from_chunks(text,cache[i],config))
        output=SemanticTokenizer(vault,[rules,resolver]).tokenize(text)
        times.append((time.perf_counter()-start)*1000)
        row=coverage(doc,output,vault)
        labels=[x["value"] for x in doc["sensitive"]]
        visible=TOKEN.sub(" ",output)
        row["legacy_hidden"]=sum(x["value"] not in visible for x in doc["sensitive"]
                                  if x["kind"] in ("PERSON","ORG"))
        row["extra_values"]=sum(not any(v in x or x in v for x in labels)
                                  for _,v in vault.known_values())
        row["changed_clean_docs"]=int(not labels and output!=text)
        mask,gold=mask_and_gold(doc,output,vault)
        if baseline is not None:
            old=baseline[i]
            row["lost_gold_chars"]=sum(bool(g and b and not a and not c.isspace())
                                      for g,b,a,c in zip(gold,old,mask,text,strict=True))
            row["recovered_gold_chars"]=sum(bool(g and a and not b and not c.isspace())
                                           for g,b,a,c in zip(gold,old,mask,text,strict=True))
            row["documents_losing_gold"]=int(row["lost_gold_chars"]>0)
        masks.append(bytes(mask))
        totals.update(row)
    return {"config":list(config),"metrics":dict(totals),"documents":len(docs),
            "mean_ms":statistics.mean(times) if cache is None else None,
            "p95_ms":statistics.quantiles(times,n=100)[94] if cache is None else None},masks


def eligible(row,base):
    m,b=row["metrics"],base["metrics"]
    return (m.get("lost_gold_chars",0)==0 and m["names_fully_hidden"]>=b["names_fully_hidden"]
            and m["legacy_hidden"]>=b["legacy_hidden"]
            and m["extra_values"]<=b["extra_values"]
            and m["extra_nonspace_chars"]<=b["extra_nonspace_chars"]
            and m["changed_clean_docs"]<=b["changed_clean_docs"])


def main():
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--threads",type=int,default=2)
    args=p.parse_args()
    socket.socket.connect=socket.socket.connect_ex=socket.create_connection=blocked
    detector=Regularized(args.root,"int8",args.threads)
    rules=PatternResolver(DEFAULT_PATTERNS+AMOUNT_PATTERNS,strict=True)
    train,diagnostic=load("abc"),load("d")
    if len(train)!=320 or len(diagnostic)!=80:
        raise ValueError("Corpus mismatch")
    detector.infer("A routine administrative message.")
    cache=[detector.infer(d["text"]) for d in train]
    base,masks=evaluate(detector,rules,train,BASE,cache)
    expected={"names_fully_hidden":495,"legacy_hidden":496,"extra_values":829,
              "extra_nonspace_chars":8740,"changed_clean_docs":44}
    if any(base["metrics"][k]!=v for k,v in expected.items()):
        raise ValueError("CP184 baseline mismatch")
    results=[]
    for cfg in GRID:
        row,_=evaluate(detector,rules,train,cfg,cache,masks)
        results.append(row)
        print(json.dumps({"boundary_dev":True,**row,"eligible":eligible(row,base)}),flush=True)
    viable=[r for r in results if eligible(r,base)]
    if not viable:
        raise ValueError("Baseline must be eligible")
    chosen=min(viable,key=lambda r:(r["metrics"]["extra_nonspace_chars"],
        r["metrics"]["extra_values"],-r["metrics"]["names_fully_hidden"],
        sum(abs(a-b) for a,b in zip(r["config"],BASE,strict=True))))
    del cache
    dev,_=evaluate(detector,rules,train,tuple(chosen["config"]),baseline=masks)
    if dev["metrics"]!=chosen["metrics"]:
        raise ValueError("Fresh inference mismatch")
    diag_base,diag_masks=evaluate(detector,rules,diagnostic,BASE)
    diag,_=evaluate(detector,rules,diagnostic,tuple(chosen["config"]),baseline=diag_masks)
    print(json.dumps({"boundary_complete":True,"configurations":len(GRID),
        "eligible_count":len(viable),"dev_base":base,"dev_selected":dev,
        "diagnostic_base":diag_base,"diagnostic_selected":diag,
        "diagnostic_gate":eligible(diag,diag_base),"independent_validation":False,
        "automatic_promotion":False}),flush=True)


if __name__=="__main__":
    main()
