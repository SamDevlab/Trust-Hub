"""CP241-242: attribute missing coverage in the existing English controls.

The 16 controls are reused diagnostic data, not an independent test. No new
thresholds, training, attack strings, or set E access. Aggregate category
counts only, with no document text or literal values in reports.
"""
import argparse
import json
import re
import socket
from collections import Counter
from pathlib import Path

from defensive_resolver_eval import block
from exact_identifier_boundaries import exact_edges
from overlap_email_integrity import BASELINE, evaluate_doc
from trusthub.vault import PatternResolver
from trusthub.vault.local_onnx_names import LocalONNXNameResolver

POLICIES=("default","strict","strict_exact")


def audit(docs,model):
    totals={p:Counter() for p in POLICIES}
    by_kind={p:{} for p in POLICIES}
    causes=Counter()
    clean_pairs=Counter()
    default=PatternResolver()
    strict=PatternResolver(strict=True)
    for doc in docs:
        text=doc["text"]
        names=list(model.find(text))
        default_spans=list(default.find(text))
        strict_spans=list(strict.find(text))
        configs={
            "default":(default_spans+names,BASELINE),
            "strict":(strict_spans+names,BASELINE),
            "strict_exact":(strict_spans+names,exact_edges),
        }
        results={p:evaluate_doc(doc,spans,fn) for p,(spans,fn) in configs.items()}
        labels=[]
        for item in doc["sensitive"]:
            pos={i for m in re.finditer(re.escape(item["value"]),text)
                 for i in range(*m.span()) if not text[i].isspace()}
            if not pos:
                raise ValueError("Missing annotation")
            labels.append((item["kind"],pos))
        raw_coverage={i for f in strict_spans+names for i in range(f.start,f.end)}
        for p,r in results.items():
            m=r["_redaction_mask"]
            totals[p].update({k:v for k,v in r.items() if not k.startswith("_") and isinstance(v,int)})
            totals[p]["changed_clean"]+=int(not labels and any(m))
            for kind,pos in labels:
                c=by_kind[p].setdefault(kind,Counter())
                c["total"]+=1
                c["full"]+=int(all(m[i] for i in pos))
                c["missing_chars"]+=sum(not m[i] for i in pos)
        exact=results["strict_exact"]["_redaction_mask"]
        legacy=results["strict"]["_redaction_mask"]
        for kind,pos in labels:
            for i in pos:
                if not exact[i]:
                    causes[f"{kind}:raw_span_present_but_visible" if i in raw_coverage
                           else f"{kind}:not_in_raw_spans"]+=1
                if legacy[i] and not exact[i]:
                    causes["unexpected_coverage_loss"]+=1
        if not labels:
            clean_pairs["documents"]+=1
            clean_pairs["default_changed"]+=int(any(results["default"]["_redaction_mask"]))
            clean_pairs["strict_changed"]+=int(any(legacy))
    for p in POLICIES:
        assert sum(c["full"] for c in by_kind[p].values())==totals[p]["fully_hidden_values"]
        assert sum(c["total"] for c in by_kind[p].values())==totals[p]["official_total"]
    return {"totals":totals,"by_kind":by_kind,"missing_character_attribution":causes,
            "clean_controls":clean_pairs}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--gliner",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    docs=json.loads(Path("benchmarks/cp215_controls.json").read_text(encoding="utf-8"))
    assert len(docs)==16 and sum(len(d["sensitive"]) for d in docs)==26
    assert sum(not d["sensitive"] for d in docs)==8
    socket.socket.connect=socket.socket.connect_ex=socket.create_connection=socket.getaddrinfo=block
    model=LocalONNXNameResolver(a.gliner,threads=2)
    result=audit(docs,model)
    historical={"default":{"official_hidden":24,"fully_hidden_values":17,"extra_nonspace_chars":50},
                "strict":{"official_hidden":25,"fully_hidden_values":24,"extra_nonspace_chars":162}}
    parity=all(result["totals"][p][k]==v for p,expected in historical.items() for k,v in expected.items())
    report={"cp241_242":True,"diagnostic_only":True,"automatic_promotion":False,
            "historical_gliner_parity":parity,
            "historical_qwen":{"official_hidden":26,"fully_hidden_values":26,
                               "extra_values":5,"extra_nonspace_chars":323},
            "current":result}
    payload=json.dumps(report,sort_keys=True)
    print(payload,flush=True)
    a.out.write_text(payload,encoding="utf-8")


if __name__=="__main__":
    main()
