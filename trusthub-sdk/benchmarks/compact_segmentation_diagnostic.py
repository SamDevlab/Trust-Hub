"""CP234-236: frozen compact model segmentation and fragmentation diagnostics.

No tuning or selection on the paired reference or set E. Segmenting sentences
can remove name context and split abbreviations; report losses, not just recall.
The Portuguese corpus is reused development evidence.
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
from lab_defensive_metrics import _summary
from local_compact_names import REFERENCE, load
from overlap_email_integrity import evaluate_doc
from pt_br_address_birth import PortugueseAddressBirth
from pt_br_structured_context_eval import ADDED_EXACT
from trusthub.vault import PatternResolver
from trusthub.vault.local_compact_names import CONFIG, LocalCompactNameResolver, consensus
from trusthub.vault.resolvers import Finding

POLICIES = ("full", "lines", "sentences")
SPLITS = {
    "lines": re.compile(r"\r?\n+"),
    "sentences": re.compile(r"\r?\n+|(?<=[!?])[ \t]+|(?<=\.)[ \t]+(?=[A-ZÀ-ÖØ-Þ])"),
}
LOCAL_EXACT = ADDED_EXACT | {
    ("DOB","pt-br-birth-date"), ("ADDRESS","pt-br-private-address")
}


def segments(text, policy):
    if policy == "full":
        if text:
            yield 0, text
        return
    start = 0
    for m in SPLITS[policy].finditer(text):
        if m.start() > start:
            yield start, text[start:m.start()]
        start = m.end()
    if start < len(text):
        yield start, text[start:]


def self_test():
    text = "Érica foi atendida. Próximo aviso!\nOutro: a.b@example.org.\n"
    assert list(segments("", "full")) == []
    for policy in POLICIES:
        parts = list(segments(text, policy))
        assert all(text[o:o+len(s)] == s for o,s in parts)
        covered = {i for o,s in parts for i in range(o,o+len(s))}
        assert all(i in covered or c.isspace() for i,c in enumerate(text))
        assert any("a.b@example.org" in s for _,s in parts)
    assert len(list(segments(text,"sentences"))) == 3
    assert len(list(segments(text,"lines"))) == 2
    print("CP234-236 segmentation offset probes passed",flush=True)


def infer(model,text,policy):
    spans=set()
    stats=Counter()
    with model._lock:
        for offset,part in segments(text,policy):
            stats["segments"] += 1
            for rows in model._engine.infer(part):
                stats["windows"] += 1
                # Tokenizer word identifiers are local to a window.
                groups=Counter(w for _,_,w,_ in rows if w is not None)
                stats["token_pieces"] += len(rows)
                stats["word_groups"] += len(groups)
                stats["fragmented_groups"] += sum(n>1 for n in groups.values())
                spans.update((offset+a,offset+b,k) for a,b,k in consensus(part,rows,CONFIG))
    result=[Finding(a,b,k,model.name) for a,b,k in sorted(spans)]
    assert all(0<=f.start<f.end<=len(text) for f in result)
    return result,stats


def audit(docs,model,localized):
    strict=PatternResolver(strict=True)
    local=PortugueseAddressBirth()
    reports={p:[] for p in POLICIES}
    diagnostics={p:Counter() for p in POLICIES}
    for doc in docs:
        text=doc["text"]
        base=list(strict.find(text))
        if localized:
            base+=list(local.find(text))
        gold={i for item in doc["sensitive"] for m in re.finditer(re.escape(item["value"]),text)
              for i in range(*m.span()) if not text[i].isspace()}
        names=[{i for m in re.finditer(re.escape(item["value"]),text)
                for i in range(*m.span()) if not text[i].isspace()}
               for item in doc["sensitive"] if item["kind"] in ("PERSON","ORG")]
        old=None
        for policy in POLICIES:
            t=time.perf_counter()
            spans,stats=infer(model,text,policy)
            # The unchanged public path must agree with our frozen full replay.
            if policy=="full":
                assert spans==list(model.find(text))
            elapsed=(time.perf_counter()-t)*1000
            if policy=="full":
                # Public-path parity call is not a latency observation.
                elapsed=None
            row=evaluate_doc(doc,base+spans,boundaries.exact_edges)
            m=row["_redaction_mask"]
            if old is None:
                old=m
            predicted={i for f in spans for i in range(f.start,f.end) if not text[i].isspace()}
            extra={i for i,c in enumerate(text) if m[i] and not c.isspace() and i not in gold}
            d=diagnostics[policy]
            d.update(stats)
            d["spans"]+=len(spans)
            d["spans_over_eight_words"]+=sum(len(text[f.start:f.end].split())>8 for f in spans)
            d["raw_model_ordinary_chars"]+=len(predicted-gold)
            d["ordinary_chars_outside_raw_model_spans"]+=len(extra-predicted)
            d["name_total"]+=len(names)
            d["name_full"]+=sum(bool(pos) and all(m[i] for i in pos) for pos in names)
            d["lost_sensitive_chars"]+=sum(bool(old[i] and not m[i]) for i in gold)
            d["gained_sensitive_chars"]+=sum(bool(m[i] and not old[i]) for i in gold)
            d["changed_clean"]+=int(not gold and any(m))
            reports[policy].append(row)
    result={}
    for policy,rows in reports.items():
        counts=Counter()
        for row in rows:
            counts.update({k:v for k,v in row.items() if not k.startswith("_") and isinstance(v,int)})
        result[policy]={"metrics":counts,"diagnostics":diagnostics[policy]}
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--compact",type=Path,required=True)
    p.add_argument("--gliner",type=Path)  # unused; compatible with inherited lab runner
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    self_test()
    docs=load("abcd")
    excluded={r[0] for r in REFERENCE}
    train=[d for i,d in enumerate(docs[:320]) if i%100 not in excluded]
    diagnostic=[d for i,d in enumerate(docs[320:],320) if i%100 not in excluded]
    pt=json.loads(Path("benchmarks/corpus/set_pt_br.json").read_text(encoding="utf-8"))
    assert len(train)==288 and len(diagnostic)==72 and len(pt)==20
    socket.socket.connect=socket.socket.connect_ex=socket.create_connection=socket.getaddrinfo=block
    model=LocalCompactNameResolver(a.compact,threads=2)
    report={"cp234_236":True,"diagnostic_only":True,"automatic_promotion":False,
            "abc":audit(train,model,False),"d":audit(diagnostic,model,False)}
    with patch.object(boundaries,"EXACT",boundaries.EXACT|LOCAL_EXACT):
        report["pt_br"]=audit(pt,model,True)
    payload=json.dumps(report,sort_keys=True)
    print(payload,flush=True)
    a.out.write_text(payload,encoding="utf-8")


if __name__=="__main__":
    main()
