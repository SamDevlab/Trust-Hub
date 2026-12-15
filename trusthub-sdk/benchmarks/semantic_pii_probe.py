"""CP199: non-generative typed-span supplement for the local name detector.

Keep original name findings and pattern detections. Only disjoint
high-confidence additional spans are allowed. Select on A-C excluding
the 40 reference documents; diagnostic D is not an independent holdout.
No text, annotation values or individual findings are emitted.
"""
import argparse
import json
import re
import socket
from collections import Counter
from pathlib import Path

import numpy as np

from defensive_resolver_eval import evaluate, block
from lab_defensive_metrics import redaction_metrics
from local_compact_names import REFERENCE, load
from trusthub.vault import PatternResolver, SemanticTokenizer, TokenVault
from trusthub.vault import local_onnx_names as model
from trusthub.vault.resolvers import Finding

LABELS = (
    ("private postal address","ADDRESS"),
    ("date of birth","DOB"),
    ("government identification number","GOVID"),
    ("tax identification number","TAXID"),
    ("bank account number","ACCOUNT"),
    ("medical record number","MRN"),
    ("case number","CASE"),
    ("credit card security code","CARDINFO"),
)
CONFIGS=(("baseline",1.0),)+tuple(("typed",v) for v in (.95,.90,.85,.80,.70,.60))
BASE=CONFIGS[0]


def typed_scores(engine, text):
    result=[]
    prefix=[]
    for label,_ in LABELS:
        prefix.extend((engine.ent,label))
    prefix.append(engine.sep)
    for offset,part in model._windows(text):
        matches=list(model.WORDS.finditer(part))
        n=len(matches)
        if not n:
            continue
        if n>engine.max_len:
            raise ValueError("Word budget exceeded")
        enc=engine.tokenizer.encode(prefix+[m.group() for m in matches],
                                    is_pretokenized=True,add_special_tokens=True)
        if len(enc.ids)>512:
            raise ValueError("Subtoken budget exceeded")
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
        if logits.shape!=(1,n,engine.width,len(LABELS)) or not np.isfinite(logits).all():
            raise ValueError("Export does not support requested typed-label interface")
        scores=1/(1+np.exp(-np.clip(logits[0],-80,80)))
        for a,w,c in np.argwhere(scores>=.60):
            a,w,c=map(int,(a,w,c))
            if a+w>=n:
                continue
            start,end=offset+matches[a].start(),offset+matches[a+w].end()
            value=text[start:end]
            # These PII categories represent addresses, dates or identifiers,
            # not bare organization/person names or generic nouns.
            if not any(ch.isdigit() for ch in value):
                continue
            result.append((float(scores[a,w,c]),start,end,LABELS[c][1]))
    return result


def disjoint(a,b,findings):
    return not any(a<f.end and f.start<b for f in findings)


def supplement(text, original, patterns, proposals, config):
    mode,threshold=config
    if mode=="baseline":
        return list(original)
    out=list(original)
    occupied=list(patterns)+out
    for score,a,b,kind in sorted(set(proposals),key=lambda x:(-x[0],x[1],x[2],x[3])):
        if score<threshold or not 0<=a<b<=len(text) or not disjoint(a,b,occupied):
            continue
        f=Finding(a,b,kind,"local-typed-pii")
        out.append(f)
        occupied.append(f)
    return out


class Replay:
    name="local-typed-pii"
    def __init__(self,findings):
        self.findings=findings
    def find(self,text):
        return self.findings
    def classify_fields(self,paths):
        return {}


class Typed:
    name="local-typed-pii"
    def __init__(self,resolver,config):
        self.resolver=resolver
        self.config=config
        self.rules=PatternResolver()
    def find(self,text):
        original=list(self.resolver.find(text))
        if self.config==BASE:
            return original
        with self.resolver._lock:
            proposals=typed_scores(self.resolver._engine,text)
        return supplement(text,original,list(self.rules.find(text)),proposals,self.config)
    def classify_fields(self,paths):
        return {}


def cache_views(resolver,docs):
    rules=PatternResolver()
    result=[]
    for doc in docs:
        text=doc["text"]
        original=list(resolver.find(text))
        with resolver._lock:
            proposals=typed_scores(resolver._engine,text)
        result.append((original,list(rules.find(text)),proposals))
    return result


def audit(docs,cache,config,baseline=None):
    total=Counter()
    masks=[]
    rules=PatternResolver()
    for i,(doc,(original,patterns,proposals)) in enumerate(zip(docs,cache,strict=True)):
        text=doc["text"]
        vault=TokenVault()
        findings=supplement(text,original,patterns,proposals,config)
        output=SemanticTokenizer(vault,[rules,Replay(findings)]).tokenize(text)
        row=redaction_metrics(doc,text,output,vault)
        total.update({k:v for k,v in row.items() if type(v) is int})
        mask=row["_redaction_mask"]
        masks.append(mask)
        total["changed_clean_documents"]+=int(not doc["sensitive"] and output!=text)
        if baseline is not None:
            gold=bytearray(len(text))
            for item in doc["sensitive"]:
                for m in re.finditer(re.escape(item["value"]),text):
                    a,b=m.span()
                    gold[a:b]=bytes([1])*(b-a)
            for g,old,new,ch in zip(gold,baseline[i],mask,text,strict=True):
                if ch.isspace():
                    continue
                total["lost_gold"]+=int(bool(g and old and not new))
                total["added_gold"]+=int(bool(g and new and not old))
                total["added_ordinary"]+=int(bool(not g and new and not old))
    m=dict(total)
    added=m.get("added_gold",0)+m.get("added_ordinary",0)
    m["incremental_precision"]=m.get("added_gold",0)/added if added else 1.0
    return m,masks


def eligible(m,b):
    return (m.get("lost_gold",0)==0 and m["official_hidden"]>=b["official_hidden"]
            and m["fully_hidden_values"]>=b["fully_hidden_values"]
            and m["incremental_precision"]>=.85
            and m["changed_clean_documents"]<=b["changed_clean_documents"])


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
    resolver=model.LocalONNXNameResolver(a.artifact,threads=2)
    # Test graph compatibility on an invented routine note before corpus evaluation.
    typed_scores(resolver._engine,"A routine administrative message.")
    cache=cache_views(resolver,train)
    base,masks=audit(train,cache,BASE)
    rows=[]
    for config in CONFIGS:
        row,_=audit(train,cache,config,masks)
        ok=eligible(row,base)
        rows.append((config,row,ok))
        print(json.dumps({"cp199_train":list(config),"metrics":row,"eligible":ok}),flush=True)
    selected=min((r for r in rows if r[2]),key=lambda r:(
        -r[1]["fully_hidden_values"],-r[1]["official_hidden"],
        r[1]["extra_nonspace_chars"],r[1]["extra_values"],r[0]!=BASE))
    config=selected[0]
    del cache
    dc=cache_views(resolver,diag)
    db,dm=audit(diag,dc,BASE)
    ds,_=audit(diag,dc,config,dm)
    report={"cp199_selection":list(config),"train_base":base,"train_selected":selected[1],
            "diagnostic_base":db,"diagnostic_selected":ds,
            "diagnostic_gate":eligible(ds,db),"paired_excluded":40,"automatic_promotion":False}
    print(json.dumps(report),flush=True)
    if config==BASE or not eligible(ds,db):
        a.out.write_text(json.dumps({"selection":report,"promising":False}),encoding="utf-8")
        return
    results=[]
    candidate=Typed(resolver,config)
    for scope,subset in (("paired-development",docs[3::10]),("all-development",docs)):
        row=evaluate(subset,candidate,scope,"gliner-typed",rules=PatternResolver())
        row["config"]=list(config)
        results.append(row)
        print(json.dumps(row),flush=True)
        a.out.write_text(json.dumps({"selection":report,"reports":results}),encoding="utf-8")


if __name__=="__main__":
    main()
