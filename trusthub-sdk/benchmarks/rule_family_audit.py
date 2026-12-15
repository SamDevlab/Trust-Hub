"""CP206: measure the contribution of existing SDK rule families.

No new patterns or attack strings. Select only on A-C excluding the
previously paired reference documents. D is a reused diagnostic.
Preserve all previously protected sensitive characters relative to the
default policy. The 95% coverage floor is a research gate, not a claim
that the prize is won.
"""
import argparse
import hashlib
import itertools
import json
import re
import socket
from collections import Counter
from pathlib import Path

from defensive_resolver_eval import block, evaluate
from lab_defensive_metrics import redaction_metrics
from local_compact_names import REFERENCE, load
from trusthub.vault import PatternResolver, SemanticTokenizer, TokenVault
from trusthub.vault import resolvers as r
from trusthub.vault.local_onnx_names import LocalONNXNameResolver

FAMILIES=tuple(p.rule for p in r.STRICT_PATTERNS)+("card-details",)
CONFIGS=tuple(tuple(k for k,enabled in zip(FAMILIES,bits,strict=True) if enabled)
              for bits in itertools.product((False,True),repeat=len(FAMILIES)))
BASE=()
STRICT=FAMILIES
COVERAGE_FLOOR=.95


class FamilyRules:
    name="patterns"
    def __init__(self,config):
        self.config=config
        self.patterns=PatternResolver(r.DEFAULT_PATTERNS+tuple(
            p for p in r.STRICT_PATTERNS if p.rule in config))
        self.card=PatternResolver(r._CARD_DETAILS)
    def find(self,text):
        yield from self.patterns.find(text)
        if "card-details" in self.config and r._CARD_MENTIONED.search(text):
            yield from self.card.find(text)
    def classify_fields(self,paths):
        return {}


class Replay:
    name="patterns"
    def __init__(self,findings):
        self.findings=findings
    def find(self,text):
        return self.findings
    def classify_fields(self,paths):
        return {}


def cache_views(docs,detector):
    views=[]
    for doc in docs:
        text=doc["text"]
        base=list(PatternResolver().find(text))
        extras={k:list(PatternResolver(tuple(p for p in r.STRICT_PATTERNS
                  if p.rule==k)).find(text)) for k in FAMILIES if k!="card-details"}
        extras["card-details"]=(list(PatternResolver(r._CARD_DETAILS).find(text))
                                if r._CARD_MENTIONED.search(text) else [])
        original=list(detector.find(text))
        full=base+[f for k in FAMILIES for f in extras[k]]
        if full!=list(PatternResolver(strict=True).find(text)):
            raise ValueError("Strict policy parity failure")
        gold=bytearray(len(text))
        for item in doc["sensitive"]:
            if not item["value"]:
                raise ValueError("Empty annotation")
            for match in re.finditer(re.escape(item["value"]),text):
                a,b=match.span()
                gold[a:b]=bytes([1])*(b-a)
        views.append((base,extras,original,gold))
    return views


def audit(docs,views,config,baseline=None):
    total=Counter()
    masks=[]
    for i,(doc,(base,extras,original,gold)) in enumerate(zip(docs,views,strict=True)):
        text=doc["text"]
        rules=base+[f for k in config for f in extras[k]]
        vault=TokenVault()
        output=SemanticTokenizer(vault,[Replay(rules),Replay(original)]).tokenize(text)
        m=redaction_metrics(doc,text,output,vault)
        total.update({k:v for k,v in m.items() if type(v) is int})
        mask=m["_redaction_mask"]
        masks.append(mask)
        total["changed_clean_documents"]+=int(not doc["sensitive"] and output!=text)
        if baseline is not None:
            for g,old,new,ch in zip(gold,baseline[i],mask,text,strict=True):
                if ch.isspace():
                    continue
                total["lost_gold"]+=int(bool(g and old and not new))
                total["added_gold"]+=int(bool(g and new and not old))
                total["added_ordinary"]+=int(bool(not g and new and not old))
    report=dict(total)
    added=report.get("added_gold",0)+report.get("added_ordinary",0)
    report["incremental_precision"]=report.get("added_gold",0)/added if added else 1.0
    return report,masks


def eligible(m,b):
    return (m["official_hidden"]>=COVERAGE_FLOOR*m["official_total"]
            and m["fully_hidden_values"]>=b["fully_hidden_values"]
            and m.get("lost_gold",0)==0)


def rank(row):
    config,m=row
    return (m["extra_values"],m["extra_nonspace_chars"],-m["fully_hidden_values"],
            -m["official_hidden"],len(config),config)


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
    detector=LocalONNXNameResolver(a.artifact,threads=2)
    cv=cache_views(train,detector)
    base,bm=audit(train,cv,BASE)
    strict,_=audit(train,cv,STRICT,bm)
    results=[]
    for config in CONFIGS:
        m,_=audit(train,cv,config,bm)
        ok=eligible(m,base)
        print(json.dumps({"cp206_train":list(config),"metrics":m,"eligible":ok}),flush=True)
        if ok:
            results.append((config,m))
    if not results:
        report={"cp206_selection":None,"train_base":base,"train_strict":strict,
                "configurations":len(CONFIGS),"automatic_promotion":False}
        print(json.dumps(report),flush=True)
        a.out.write_text(json.dumps(report),encoding="utf-8")
        return
    config,m=min(results,key=rank)
    del cv
    dv=cache_views(diag,detector)
    db,dm=audit(diag,dv,BASE)
    ds,_=audit(diag,dv,config,dm)
    dstrict,_=audit(diag,dv,STRICT,dm)
    gate=(eligible(ds,db) and ds["extra_values"]<dstrict["extra_values"]
          and ds["extra_nonspace_chars"]<=dstrict["extra_nonspace_chars"])
    report={"cp206_selection":list(config),"train_base":base,"train_strict":strict,
            "train_selected":m,"diagnostic_base":db,"diagnostic_strict":dstrict,
            "diagnostic_selected":ds,"diagnostic_gate":gate,
            "configurations":len(CONFIGS),"eligible":len(results),
            "paired_excluded":40,"automatic_promotion":False}
    print(json.dumps(report),flush=True)
    a.out.write_text(json.dumps({"selection":report}),encoding="utf-8")
    if not gate:
        return
    reports=[]
    for scope,subset in (("paired-development",docs[3::10]),("all-development",docs)):
        row=evaluate(subset,detector,scope,"gliner-family",rules=FamilyRules(config))
        row["config"]=list(config)
        reports.append(row)
        print(json.dumps(row),flush=True)
        a.out.write_text(json.dumps({"selection":report,"reports":reports}),encoding="utf-8")


if __name__=="__main__":
    main()
