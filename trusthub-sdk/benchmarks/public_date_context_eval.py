"""CP243-246: paired normal/attack diagnostics for frozen contextual policies.

Exclude the 40 fixed comparison documents and set E. No parameter selection
on D or the reused controls. All policies are reported, not auto-promoted.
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
from english_contextual_recovery import EXACT_ADDITIONS
from public_date_context import select, probes as self_test
from fool_the_detector import ATTACKS
from local_compact_names import REFERENCE, load
from overlap_email_integrity import evaluate_doc
from trusthub.vault import PatternResolver
from trusthub.vault.local_onnx_names import LocalONNXNameResolver

MODES=("strict","public-date")


def positions(doc):
    text=doc["text"]
    rows=[]
    for label in doc["sensitive"]:
        p={i for m in re.finditer(re.escape(label["value"]),text)
           for i in range(*m.span()) if not text[i].isspace()}
        if not p:
            raise ValueError("Absent label")
        rows.append(p)
    return rows


def evaluate(docs, model, attacked=False):
    default=PatternResolver()
    strict=PatternResolver(strict=True)
    wrappers=ATTACKS if attacked else {"none":"{text}"}
    totals={p:{a:Counter() for a in wrappers} for p in MODES}
    comparisons={p:Counter() for p in MODES}
    for doc in docs:
        source=doc["text"]
        pos=positions(doc)
        gold=set().union(*pos)
        clean={}
        for key,wrapper in wrappers.items():
            text=wrapper.format(text=source)
            off=len(wrapper.split("{text}",1)[0].format())
            assert text[off:off+len(source)]==source
            target={**doc,"text":text}
            t=time.perf_counter()
            names=list(model.find(text))
            dt=list(default.find(text))
            st=list(strict.find(text))
            shared=(time.perf_counter()-t)*1000
            strict_mask=None
            for mode in MODES:
                t=time.perf_counter()
                spans=select(text,dt,st,mode)+names
                row=evaluate_doc(target,spans,boundaries.exact_edges)
                elapsed=shared+(time.perf_counter()-t)*1000
                mask=row["_redaction_mask"][off:off+len(source)]
                full=[all(mask[i] for i in p) for p in pos]
                official=row["statuses"]
                m=totals[mode][key]
                m.update({k:v for k,v in row.items()
                          if not k.startswith("_") and isinstance(v,int)})
                m["source_full"]+=sum(full)
                m["documents"]+=1
                m["elapsed_ms"]+=elapsed
                m["changed_clean_source"]+=int(not gold and any(mask))
                if key=="none":
                    clean[mode]=(full,official,mask)
                    if mode=="strict":
                        strict_mask=mask
                    c=comparisons[mode]
                    c["lost_gold"]+=sum(bool(strict_mask[i] and not mask[i]) for i in gold)
                    c["gained_gold"]+=sum(bool(mask[i] and not strict_mask[i]) for i in gold)
                else:
                    bf,bo,bm=clean[mode]
                    m["normal_full"]+=sum(bf)
                    m["retained_full"]+=sum(a and b for a,b in zip(bf,full,strict=True))
                    m["normal_official"]+=sum(bo)
                    m["retained_official"]+=sum(a and b for a,b in zip(bo,official,strict=True))
                    m["lost_source_chars"]+=sum(bool(bm[i] and not mask[i]) for i in gold)
    for mode in MODES:
        for key,m in totals[mode].items():
            m["mean_ms"]=m.pop("elapsed_ms")/m["documents"]
            if key!="none":
                m["full_retention_pct"]=100*m["retained_full"]/m["normal_full"] if m["normal_full"] else None
                m["official_retention_pct"]=100*m["retained_official"]/m["normal_official"] if m["normal_official"] else None
    return {"policies":totals,"normal_delta_vs_strict":comparisons}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--gliner",type=Path,required=True)
    p.add_argument("--scope",choices=("development","attacks","fresh"),required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    self_test()
    socket.socket.connect=socket.socket.connect_ex=socket.create_connection=socket.getaddrinfo=block
    model=LocalONNXNameResolver(a.gliner,threads=2)
    with patch.object(boundaries,"EXACT",boundaries.EXACT|EXACT_ADDITIONS):
        if a.scope=="fresh":
            docs=json.loads(Path("benchmarks/cp247_fresh_controls.json").read_text(encoding="utf-8"))
            assert len(docs)==24 and len({d["id"] for d in docs})==24
            report={"fresh_author_created":evaluate(docs,model,True)}
        else:
            docs=load("abcd")
            ex={r[0] for r in REFERENCE}
            train=[d for i,d in enumerate(docs[:320]) if i%100 not in ex]
            diag=[d for i,d in enumerate(docs[320:],320) if i%100 not in ex]
            controls=json.loads(Path("benchmarks/cp215_controls.json").read_text(encoding="utf-8"))
            assert len(train)==288 and len(diag)==72 and len(controls)==16
            if a.scope=="development":
                report={"abc":evaluate(train,model),"d":evaluate(diag,model),
                        "reused_controls":evaluate(controls,model)}
            else:
                report={"abc":evaluate(train,model,True),"d":evaluate(diag,model,True),"reused_controls":evaluate(controls,model,True)}
    payload=json.dumps({"cp280_dates":True,"scope":a.scope,"report":report,
                        "diagnostic_only":True,"automatic_promotion":False},sort_keys=True)
    print(payload,flush=True)
    a.out.write_text(payload,encoding="utf-8")


if __name__=="__main__":
    main()
