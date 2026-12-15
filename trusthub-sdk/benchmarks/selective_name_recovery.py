"""Frozen GLiNER/BERT complement: bounded same-type name boundary recovery.

Compare conservative expansion with unfiltered union on development sets.
Do not read E or the 40 fixed comparison documents. No production changes.
"""
import argparse
import json
import re
import socket
import time
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import exact_identifier_boundaries as boundaries
from defensive_resolver_eval import block
from local_compact_names import REFERENCE, load
from overlap_email_integrity import evaluate_doc
from pt_br_address_birth import PortugueseAddressBirth
from compact_segmentation_diagnostic import LOCAL_EXACT
from trusthub.vault import PatternResolver
from trusthub.vault.local_compact_names import LocalCompactNameResolver
from trusthub.vault.local_onnx_names import LocalONNXNameResolver
from trusthub.vault.resolvers import Finding

POLICIES = ("gliner", "compact", "union", "word-edge", "one-word")
WORD = re.compile(r"[^\W\d_]+(?:['’-][^\W\d_]+)*")
ALLOWED = re.compile(r"[^\W\d_]+(?:[ '’-][^\W\d_]+)*", re.UNICODE)


def select(text, primary, secondary, policy):
    if policy == "gliner":
        return list(primary)
    if policy == "compact":
        return list(secondary)
    if policy == "union":
        return list(primary) + list(secondary)
    if policy not in ("word-edge", "one-word"):
        raise ValueError("Unknown policy")
    result = list(primary)
    for f in primary:
        options = []
        for p in secondary:
            if p.kind != f.kind or not (p.start <= f.start < f.end <= p.end):
                continue
            if (p.start,p.end)==(f.start,f.end):
                continue
            if any(p.start < q.end and q.start < p.end for q in primary if q != f):
                continue
            left,right=text[p.start:f.start],text[f.end:p.end]
            if len(left)+len(right)>24:
                continue
            if not ALLOWED.fullmatch(text[p.start:p.end].strip()):
                continue
            if policy=="word-edge":
                if any(c.isspace() for c in left+right):
                    continue
                if left and not (left[-1].isalpha() and text[f.start].isalpha()):
                    continue
                if right and not (right[0].isalpha() and text[f.end-1].isalpha()):
                    continue
            elif len(WORD.findall(left))+len(WORD.findall(right))>1:
                continue
            options.append(p)
        if options:
            # Deterministic smallest supported extension, rather than a union
            # of mutually inconsistent proposed boundaries.
            p=min(options,key=lambda q:(q.end-q.start,q.start,q.end))
            result.append(Finding(p.start,p.end,f.kind,"lab-bounded-name-extension"))
    return result


def probe():
    text="Notice: Ana Silva met João Costa."
    a=text.index("Ana")
    b=text.index("Silva")+len("Silva")
    partial=Finding(a,a+3,"PERSON","g")
    full=Finding(a,b,"PERSON","b")
    assert select(text,[partial],[full],"word-edge")==[partial]
    assert select(text,[partial],[full],"one-word")[-1].end==b
    truncated=Finding(a,b-2,"PERSON","g")
    assert select(text,[truncated],[full],"word-edge")[-1].end==b
    other=Finding(a,b,"ORG","b")
    assert select(text,[partial],[other],"one-word")==[partial]
    adjacent=Finding(text.index("Silva"),b,"PERSON","g")
    assert select(text,[partial,adjacent],[full],"one-word")==[partial,adjacent]
    broad=Finding(a,len(text)-1,"PERSON","b")
    assert select(text,[partial],[broad],"one-word")==[partial]
    assert select(text,[],[full],"one-word")==[]
    print("CP237-239: seven boundary recovery probes passed",flush=True)


def audit(docs,g,c,localized=False):
    rules=PatternResolver(strict=True)
    local=PortugueseAddressBirth()
    totals={p:Counter() for p in POLICIES}
    timings={p:[] for p in POLICIES}
    for doc in docs:
        text=doc["text"]
        base=list(rules.find(text))
        if localized:
            base+=list(local.find(text))
        t=time.perf_counter()
        primary=list(g.find(text))
        gt=(time.perf_counter()-t)*1000
        t=time.perf_counter()
        secondary=list(c.find(text))
        ct=(time.perf_counter()-t)*1000
        positions=[(item["kind"],{i for m in re.finditer(re.escape(item["value"]),text)
                    for i in range(*m.span()) if not text[i].isspace()})
                   for item in doc["sensitive"]]
        gold=set().union(*(p for _,p in positions))
        old=None
        for policy in POLICIES:
            t=time.perf_counter()
            spans=select(text,primary,secondary,policy)
            row=evaluate_doc(doc,base+spans,boundaries.exact_edges)
            overhead=(time.perf_counter()-t)*1000
            timings[policy].append(overhead+(ct if policy!="gliner" else 0)+(gt if policy!="compact" else 0))
            m=row["_redaction_mask"]
            if old is None:
                old=m
            totals[policy].update({k:v for k,v in row.items() if not k.startswith("_") and isinstance(v,int)})
            d=totals[policy]
            d["name_total"]+=sum(k in ("PERSON","ORG") for k,_ in positions)
            d["name_full"]+=sum(k in ("PERSON","ORG") and bool(pos) and all(m[i] for i in pos) for k,pos in positions)
            d["lost_gold"]+=sum(bool(old[i] and not m[i]) for i in gold)
            d["gained_gold"]+=sum(bool(m[i] and not old[i]) for i in gold)
            d["added_ordinary"]+=sum(bool(m[i] and not old[i]) for i,ch in enumerate(text) if not ch.isspace() and i not in gold)
            d["changed_clean"]+=int(not gold and any(m))
            d["extra_findings"]+=max(0,len(spans)-len(primary))
    baseline=totals["gliner"]
    result={}
    for p,m in totals.items():
        gate=(m["lost_gold"]==0 and m["fully_hidden_values"]>=baseline["fully_hidden_values"]
              and m["extra_values"]<=baseline["extra_values"]
              and m["extra_nonspace_chars"]<=baseline["extra_nonspace_chars"]
              and m["changed_clean"]<=baseline["changed_clean"])
        result[p]={"metrics":m,"preservation_gate":gate,
                   "diagnostic_mean_ms_including_scoring":sum(timings[p])/len(docs)}
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--compact",type=Path,required=True)
    p.add_argument("--gliner",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    probe()
    docs=load("abcd")
    excluded={r[0] for r in REFERENCE}
    train=[d for i,d in enumerate(docs[:320]) if i%100 not in excluded]
    diag=[d for i,d in enumerate(docs[320:],320) if i%100 not in excluded]
    pt=json.loads(Path("benchmarks/corpus/set_pt_br.json").read_text(encoding="utf-8"))
    assert len(train)==288 and len(diag)==72 and len(pt)==20
    socket.socket.connect=socket.socket.connect_ex=socket.create_connection=socket.getaddrinfo=block
    c=LocalCompactNameResolver(a.compact,threads=2)
    g=LocalONNXNameResolver(a.gliner,threads=2)
    report={"cp237_239":True,"automatic_promotion":False,"diagnostic_only":True,
            "abc":audit(train,g,c),"d":audit(diag,g,c)}
    with patch.object(boundaries,"EXACT",boundaries.EXACT|LOCAL_EXACT):
        report["pt_br"]=audit(pt,g,c,True)
    payload=json.dumps(report,sort_keys=True)
    print(payload,flush=True)
    a.out.write_text(payload,encoding="utf-8")


if __name__=="__main__":
    main()
