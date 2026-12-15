"""CP194: complementary token/span classifier evidence for name detection.

Independent from the competitor's implementation. Model choices and
thresholds are selected only on A-C excluding the fixed Qwen comparison
documents. D is diagnostic, not independent. No automatic promotion.
"""
import argparse
import hashlib
import json
import re
import socket
import statistics
import time
from collections import Counter
from pathlib import Path

from lab_defensive_metrics import redaction_metrics
from local_compact_names import REFERENCE, coverage, load
from trusthub.vault import (
    AMOUNT_PATTERNS, DEFAULT_PATTERNS, PatternResolver, SemanticTokenizer, TokenVault,
)
from trusthub.vault import local_compact_names as compact
from trusthub.vault import local_onnx_names as gliner
from trusthub.vault.resolvers import Finding
from trusthub.vault.tokens import TOKEN

BASE=("compact",0.0,0.0,"primary")
CONFIGS=[BASE,("gliner",0.0,0.0,"primary"),("union",0.0,0.0,"cover")]
CONFIGS += [(primary,g,c,boundary)
    for primary in ("compact-primary","gliner-primary","agreement-gliner","agreement-compact")
    for g in (.45,.65,.80)
    for c in (-2.0,0.0,2.0)
    for boundary in ("primary","cover")]


def blocked(*args, **kwargs):
    raise RuntimeError("Network disabled during evaluation")


def evidence(text, cmodel, gmodel):
    cs={}
    for rows in cmodel._engine.infer(text):
        spans=compact.consensus(text,rows,compact.CONFIG)
        words=compact.units(rows,"word")
        for a,b,k in spans:
            ids=(1,2) if k=="PERSON" else (3,4)
            scores=[float(max(e[j] for j in ids)-e[0]) for x,y,e in words
                    if min(b,y)>max(a,x)]
            if not scores:
                raise ValueError("Missing token evidence")
            # Mean raw logit margin avoids treating one high-scoring word
            # as sufficient evidence for an arbitrarily long entity.
            key=(a,b,k)
            cs[key]=max(cs.get(key,-1e30),statistics.mean(scores))
    gs={}
    for offset,matches,scores in gliner._infer(gmodel._engine,text):
        starts={m.start()+offset:i for i,m in enumerate(matches)}
        ends={m.end()+offset:i for i,m in enumerate(matches)}
        for a,b,k in gliner._refine(offset,matches,scores,gliner.CONFIG):
            start,end=starts[a],ends[b]
            conf=float(scores[start,end-start,gliner.KINDS.index(k)])
            key=(a,b,k)
            gs[key]=max(gs.get(key,0.0),conf)
    return cs,gs


def intersects(a,b,typed=True):
    return (not typed or a[2]==b[2]) and min(a[1],b[1])>max(a[0],b[0])


def fuse(views, config):
    cs,gs=views
    mode,gmin,cmin,boundary=config
    if mode=="compact":
        return set(cs)
    if mode=="gliner":
        return set(gs)
    if mode=="union":
        return set(cs)|set(gs)
    gfirst=mode in ("gliner-primary","agreement-gliner")
    first,second=(gs,cs) if gfirst else (cs,gs)
    first_min,second_min=(gmin,cmin) if gfirst else (cmin,gmin)
    picked=set()
    for span,conf in sorted(first.items()):
        matches=[other for other in second if intersects(span,other)]
        if mode.endswith("-primary") or matches or conf>=first_min:
            picked.add(span)
            if boundary=="cover":
                picked.update(matches)
    # A second-model span without overlap needs its own evidence.
    # Cross-kind overlap is not agreement; preserve the primary type.
    for span,conf in sorted(second.items()):
        if not any(intersects(span,other,typed=False) for other in picked):
            if conf>=second_min:
                picked.add(span)
    return picked


class Replay:
    name="lab-model-agreement"
    def __init__(self,spans):
        self.spans=spans
    def find(self,text):
        return [Finding(a,b,k,self.name) for a,b,k in sorted(self.spans)]
    def classify_fields(self,paths):
        return {}


class Fresh:
    name="lab-model-agreement"
    def __init__(self,cmodel,gmodel,config):
        self.cmodel,self.gmodel,self.config=cmodel,gmodel,config
    def find(self,text):
        if self.config[0]=="compact":
            return self.cmodel.find(text)
        if self.config[0]=="gliner":
            return self.gmodel.find(text)
        spans=fuse(evidence(text,self.cmodel,self.gmodel),self.config)
        return Replay(spans).find(text)
    def classify_fields(self,paths):
        return {}


def audit(docs,rules,config,views=None,baseline=None,live=None):
    totals=Counter()
    masks=[]
    times=[]
    for i,doc in enumerate(docs):
        text=doc["text"]
        vault=TokenVault()
        resolver=live if live is not None else Replay(fuse(views[i],config))
        start=time.perf_counter()
        output=SemanticTokenizer(vault,[rules,resolver]).tokenize(text)
        times.append((time.perf_counter()-start)*1000)
        row=coverage(doc,output,vault)
        metrics=redaction_metrics(doc,text,output,vault)
        row["legacy_hidden"]=sum(item["value"] not in TOKEN.sub(" ",output)
            for item in doc["sensitive"] if item["kind"] in ("PERSON","ORG"))
        for key in ("extra_values","official_hidden","official_total","fully_hidden_values",
                    "sensitive_chars_hidden","sensitive_chars_total"):
            row[key]=metrics[key]
        row["changed_clean_docs"]=int(not doc["sensitive"] and output!=text)
        mask=metrics["_redaction_mask"]
        if baseline is not None:
            gold=bytearray(len(text))
            for item in doc["sensitive"]:
                for match in re.finditer(re.escape(item["value"]),text):
                    a,b=match.span()
                    gold[a:b]=bytes([1])*(b-a)
            row["lost_gold_chars"]=sum(bool(g and b and not a and not ch.isspace())
                for g,b,a,ch in zip(gold,baseline[i],mask,text,strict=True))
            row["recovered_gold_chars"]=sum(bool(g and a and not b and not ch.isspace())
                for g,b,a,ch in zip(gold,baseline[i],mask,text,strict=True))
        totals.update(row)
        masks.append(mask)
    report={"config":list(config),"documents":len(docs),"metrics":dict(totals),
            "mean_ms":statistics.mean(times) if live is not None else None,
            "p95_ms":statistics.quantiles(times,n=100)[94] if live is not None else None}
    return report,masks


def qualified(row,base,strict=False):
    a,b=row["metrics"],base["metrics"]
    return (a["names_fully_hidden"]>=b["names_fully_hidden"]
            and a["names_fully_hidden"]*100>=95*a["names_total"]
            and a["legacy_hidden"]>=b["legacy_hidden"]
            and a["official_hidden"]>=b["official_hidden"]
            and a["extra_values"]<=b["extra_values"]
            and a["extra_nonspace_chars"]<=b["extra_nonspace_chars"]
            and (not strict or a.get("lost_gold_chars",0)==0))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("compact",type=Path)
    p.add_argument("gliner",type=Path)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    docs=load("abcd")
    if len(docs)!=400:
        raise ValueError("Corpus mismatch")
    exclude={r[0] for r in REFERENCE}
    train_idx=[i for i in range(320) if i%100 not in exclude]
    diag_idx=[i for i in range(320,400) if i%100 not in exclude]
    if len(train_idx)!=288 or len(diag_idx)!=72:
        raise ValueError("Exclusion mismatch")
    socket.socket.connect=socket.socket.connect_ex=socket.create_connection=blocked
    cmodel=compact.LocalCompactNameResolver(args.compact,threads=2)
    gmodel=gliner.LocalONNXNameResolver(args.gliner,threads=2)
    rules=PatternResolver(DEFAULT_PATTERNS+AMOUNT_PATTERNS,strict=True)
    cmodel.find("Routine administrative note.")
    gmodel.find("Routine administrative note.")
    train=[docs[i] for i in train_idx]
    train_views=[evidence(d["text"],cmodel,gmodel) for d in train]
    base,masks=audit(train,rules,BASE,train_views)
    rows=[]
    for config in CONFIGS:
        row,_=audit(train,rules,config,train_views,masks)
        row["qualified"]=qualified(row,base)
        row["strict_qualified"]=qualified(row,base,True)
        rows.append(row)
        print(json.dumps({"cp194_development":row}),flush=True)
    strict=[row for row in rows if row["strict_qualified"]]
    feasible=[row for row in rows if row["qualified"]]
    # Freeze one research candidate on A-C, prioritizing complete names,
    # then less ordinary text and fewer unnecessary values.
    def rank(row):
        m=row["metrics"]
        return (-m["names_fully_hidden"],m["extra_nonspace_chars"],
                m["extra_values"],m.get("lost_gold_chars",0))
    selected=min(feasible,key=rank) if feasible else None
    best_strict=min(strict,key=rank) if strict else None
    config=tuple(selected["config"]) if selected else BASE
    print(json.dumps({"cp194_selection":{"baseline":base,"selected":selected,
        "best_strict":best_strict,"qualified":len(feasible),"strict_qualified":len(strict),
        "configurations":len(rows),"paired_documents_excluded":40}}),flush=True)
    del train_views
    diagnostic=[docs[i] for i in diag_idx]
    diagnostic_views=[evidence(d["text"],cmodel,gmodel) for d in diagnostic]
    diag_base,diag_masks=audit(diagnostic,rules,BASE,diagnostic_views)
    diag,_=audit(diagnostic,rules,config,diagnostic_views,diag_masks)
    diag_gate=qualified(diag,diag_base)
    # No re-selection using D or the Qwen sample.
    full_base,full_masks=audit(docs,rules,BASE,live=Fresh(cmodel,gmodel,BASE))
    full,_=audit(docs,rules,config,baseline=full_masks,live=Fresh(cmodel,gmodel,config))
    for shard, expected, *_ in REFERENCE:
        actual=hashlib.sha256(json.dumps(docs[shard::100],ensure_ascii=False,sort_keys=True,
                                         separators=(",",":")).encode()).hexdigest()
        if actual!=expected:
            raise ValueError("Paired Qwen inputs do not match")
    paired=[docs[i] for i in range(400) if i%100 in exclude]
    paired_views=[evidence(d["text"],cmodel,gmodel) for d in paired]
    paired_base,paired_masks=audit(paired,rules,BASE,paired_views)
    paired_selected,_=audit(paired,rules,config,paired_views,paired_masks)
    report={"cp194_complete":True,"selected":list(config),"development_candidate":selected is not None,
            "diagnostic_baseline":diag_base,"diagnostic":diag,"diagnostic_gate":diag_gate,
            "full_baseline":full_base,"full":full,"full_quality_gate":qualified(full,full_base),
            "full_strict_gate":qualified(full,full_base,True),
            "ci_under_100ms":full["mean_ms"]<100,"paired_baseline":paired_base,
            "paired":paired_selected,"qwen_paired_reference":{"extra_values":116,"extra_nonspace_chars":1249,
            "names_fully_hidden":64,"names_total":67},
            "independent_validation":False,"ordinary_hardware_validated":False,
            "automatic_promotion":False}
    print(json.dumps(report),flush=True)
    args.out.write_text(json.dumps(report),encoding="utf-8")


if __name__=="__main__":
    main()
