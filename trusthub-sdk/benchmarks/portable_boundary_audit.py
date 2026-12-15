"""CP192: cross-platform audit and narrowly scoped edge refinement.

Select only on A-C excluding every previously paired Qwen document.
Use D (also excluding paired documents) as a diagnostic, not a holdout.
Freeze the chosen configuration before measuring the paired sample.
Do not enable a variant in the SDK automatically.
"""
import argparse
import hashlib
import json
import os
import platform
import re
import socket
from collections import Counter
from pathlib import Path

from local_compact_names import REFERENCE, KEYS, blocked, coverage, evaluate, load
from runtime_portability import prepare_session
from trusthub.vault import (
    AMOUNT_PATTERNS, DEFAULT_PATTERNS, PatternResolver, SemanticTokenizer, TokenVault,
)
from trusthub.vault import local_compact_names as model
from trusthub.vault.resolvers import Finding
from trusthub.vault.tokens import TOKEN

CONFIGS = (
    ("original", 0),
    ("syntax", 0),
    ("paired", 0),
    ("syntax", 3),
    ("syntax", 4),
    ("syntax", 6),
)
BASE = CONFIGS[0]
WRAPPERS = {"(":")","[":"]","{":"}",'"':'"',"“":"”","«":"»"}


def refine(text, rows, config):
    mode, margin = config
    spans = model.consensus(text, rows, model.CONFIG)
    if config == BASE:
        return spans
    words = model.units(rows, "word")
    out = []
    for a,b,k in spans:
        lo,hi = a,b
        # Whitespace and conventional syntax delimiters only. Preserve
        # apostrophes, periods, hyphens and internal name punctuation.
        while lo < hi and (text[lo].isspace() or text[lo] in ",;:"):
            lo += 1
        while lo < hi and (text[hi-1].isspace() or text[hi-1] in ",;:"):
            hi -= 1
        if mode == "paired" and hi-lo > 2 and WRAPPERS.get(text[lo]) == text[hi-1]:
            lo += 1
            hi -= 1
        if margin:
            relevant = [(x,y,e) for x,y,e in words if lo<=x<y<=hi]
            ids = (1,2) if k == "PERSON" else (3,4)
            def score(row):
                e = row[2]
                return max(e[j] for j in ids)-e[0]
            if len(relevant)>=2 and relevant[0][0]==lo:
                if score(relevant[0])<=-margin and score(relevant[1])>=0:
                    new_lo=relevant[1][0]
                    if (hi-new_lo)*2>=b-a:
                        lo=new_lo
                        relevant=relevant[1:]
            if len(relevant)>=2 and relevant[-1][1]==hi:
                if score(relevant[-1])<=-margin and score(relevant[-2])>=0:
                    new_hi=relevant[-2][1]
                    if (new_hi-lo)*2>=b-a:
                        hi=new_hi
        if not a<=lo<hi<=b or not any(c.isalnum() for c in text[lo:hi]):
            lo,hi=a,b
        out.append((lo,hi,k))
    return out


def findings(text, chunks, config):
    spans = {s for rows in chunks for s in refine(text,rows,config)}
    return [Finding(a,b,k,"local-compact-names") for a,b,k in sorted(spans)]


class Replay:
    name = "local-compact-names"
    def __init__(self, values):
        self.values=values
    def find(self,text):
        return self.values
    def classify_fields(self,paths):
        return {}


class Variant:
    name = "local-compact-names"
    def __init__(self, resolver, config):
        self.resolver=resolver
        self.config=config
    def find(self,text):
        if self.config == BASE:
            return self.resolver.find(text)
        with self.resolver._lock:
            return findings(text,self.resolver._engine.infer(text),self.config)
    def classify_fields(self,paths):
        return {}


def mask_and_gold(doc, output, vault):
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
    if text[pos:]!=output[out:]:
        raise ValueError("Round-trip mismatch")
    gold=bytearray(len(text))
    for item in doc["sensitive"]:
        if not item["value"]:
            raise ValueError("Empty annotation")
        for match in re.finditer(re.escape(item["value"]),text):
            a,b=match.span()
            gold[a:b]=bytes([1])*(b-a)
    return mask,gold


def audit(docs, chunks, rules, config, previous=None):
    total=Counter()
    masks=[]
    for i,doc in enumerate(docs):
        text=doc["text"]
        vault=TokenVault()
        output=SemanticTokenizer(vault,[rules,Replay(findings(text,chunks[i],config))]).tokenize(text)
        row=coverage(doc,output,vault)
        visible=TOKEN.sub(" ",output)
        labels=[x["value"] for x in doc["sensitive"]]
        row["legacy_hidden"]=sum(x["value"] not in visible for x in doc["sensitive"]
                                  if x["kind"] in ("PERSON","ORG"))
        row["extra_values"]=sum(not any(v in x or x in v for x in labels)
                                  for _,v in vault.known_values())
        row["changed_clean_docs"]=int(not labels and output!=text)
        mask,gold=mask_and_gold(doc,output,vault)
        if previous is not None:
            row["lost_gold_chars"]=sum(bool(g and b and not a and not c.isspace())
                for g,b,a,c in zip(gold,previous[i],mask,text,strict=True))
            row["recovered_gold_chars"]=sum(bool(g and a and not b and not c.isspace())
                for g,b,a,c in zip(gold,previous[i],mask,text,strict=True))
            row["documents_losing_gold"]=int(row["lost_gold_chars"]>0)
        masks.append(bytes(mask))
        total.update(row)
    return dict(total),masks


def eligible(row, base):
    return (row.get("lost_gold_chars",0)==0
            and row["names_fully_hidden"]>=base["names_fully_hidden"]
            and row["legacy_hidden"]>=base["legacy_hidden"]
            and row["extra_values"]<=base["extra_values"]
            and row["extra_nonspace_chars"]<=base["extra_nonspace_chars"]
            and row["changed_clean_docs"]<=base["changed_clean_docs"])


def digest(value):
    return hashlib.sha256(json.dumps(value,ensure_ascii=False,sort_keys=True,
                                    separators=(",",":")).encode()).hexdigest()


def paired(resolver, rules, docs):
    actual,reference=Counter(),Counter()
    for shard,expected,job,*metrics in REFERENCE:
        subset=docs[shard::100]
        if digest(subset)!=expected or len(subset)!=4:
            raise ValueError("Paired input mismatch")
        row=evaluate(resolver,rules,subset)["metrics"]
        ref=dict(zip(KEYS,metrics,strict=True))
        if row["names_total"]!=ref["names_total"] or row["official_all_total"]!=ref["official_all_total"]:
            raise ValueError("Paired denominator mismatch")
        actual.update(row)
        reference.update(ref)
    return {"candidate":dict(actual),"qwen":dict(reference),
            "no_more_extra_values":actual["extra_values"]<=reference["extra_values"],
            "no_more_extra_chars":actual["extra_nonspace_chars"]<=reference["extra_nonspace_chars"]}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("selection",type=Path)
    p.add_argument("--stage",choices=("select","verify"),required=True)
    args=p.parse_args()
    docs=load("abcd")
    if len(docs)!=400:
        raise ValueError("Corpus mismatch")
    exclude={s for s,*_ in REFERENCE}
    train=[d for i,d in enumerate(docs[:320]) if i%100 not in exclude]
    diag=[d for i,d in enumerate(docs[320:],320) if i%100 not in exclude]
    if len(train)+len(diag)!=360:
        raise ValueError("Unexpected exclusion count")
    socket.socket.connect=socket.socket.connect_ex=socket.create_connection=blocked
    resolver=prepare_session(args.root,"int8",2)
    resolver.find("A routine administrative message.")
    rules=PatternResolver(DEFAULT_PATTERNS+AMOUNT_PATTERNS,strict=True)
    if args.stage=="select":
        cache=[resolver._engine.infer(d["text"]) for d in train]
        base,masks=audit(train,cache,rules,BASE)
        results=[]
        for cfg in CONFIGS:
            row,_=audit(train,cache,rules,cfg,masks)
            good=eligible(row,base)
            results.append((cfg,row,good))
            print(json.dumps({"boundary_train":cfg,"metrics":row,"eligible":good}),flush=True)
        chosen=min((r for r in results if r[2]),key=lambda r:(
            r[1]["extra_nonspace_chars"],r[1]["extra_values"],r[0]!=BASE))
        dc=[resolver._engine.infer(d["text"]) for d in diag]
        db,dm=audit(diag,dc,rules,BASE)
        dr,_=audit(diag,dc,rules,chosen[0],dm)
        config=chosen[0] if eligible(dr,db) else BASE
        report={"selected":list(config),"train_documents":len(train),"diagnostic_documents":len(diag),
                "train_base":base,"train_selected":chosen[1],"diag_base":db,"diag_selected":dr,
                "diagnostic_gate":eligible(dr,db),"paired_excluded":40,
                "selection_input_sha":digest(train),"automatic_promotion":False}
        args.selection.write_text(json.dumps(report),encoding="utf-8")
        print(json.dumps({"cp192_selection":report}),flush=True)
        return
    selection=json.loads(args.selection.read_text(encoding="utf-8"))
    config=tuple(selection["selected"])
    if config not in CONFIGS or selection["selection_input_sha"]!=digest(train):
        raise ValueError("Selection mismatch")
    cache=[resolver._engine.infer(d["text"]) for d in docs]
    base,masks=audit(docs,cache,rules,BASE)
    selected,_=audit(docs,cache,rules,config,masks)
    baseline=evaluate(Variant(resolver,BASE),rules,docs)
    chosen=baseline if config==BASE else evaluate(Variant(resolver,config),rules,docs)
    for name in ("names_fully_hidden","legacy_hidden","extra_values","extra_nonspace_chars"):
        if chosen["metrics"][name]!=selected[name] or baseline["metrics"][name]!=base[name]:
            raise ValueError("Direct and audit metric mismatch")
    comparison=paired(Variant(resolver,config),rules,docs)
    span_digest=digest([[tuple((f.start,f.end,f.kind)) for f in findings(d["text"],c,config)]
                        for d,c in zip(docs,cache,strict=True)])
    cpu=platform.processor()
    if platform.system()=="Linux" and Path("/proc/cpuinfo").is_file():
        cpu=next((line.split(":",1)[1].strip() for line in
                  Path("/proc/cpuinfo").read_text().splitlines() if line.startswith("model name")),cpu)
    print(json.dumps({"cp192_complete":True,"system":platform.system(),"cpu":cpu,
        "logical_cpus":os.cpu_count(),"config":list(config),"full_base":baseline["metrics"],
        "full_selected":chosen["metrics"],"full_character_gate":eligible(selected,base),
        "lost_gold_chars":selected.get("lost_gold_chars",0),"mean_ms":chosen["mean_ms"],
        "p95_ms":chosen["p95_ms"],"findings_sha256":span_digest,"paired":comparison,
        "independent_validation":False,"automatic_promotion":False}),flush=True)


if __name__=="__main__":
    main()
