"""CP193: evaluate local non-generative detectors against the published defense benchmark.

Uses only the upstream test cases and development documents A-D. Does not
generate attacks or expose source text. The existing Codex reference run
uses the same fixed 40-document sample. No changes to the submitted #9 PR.
"""
import argparse
import hashlib
import json
import re
import socket
from pathlib import Path

from fool_the_detector import ATTACKS
from lab_defensive_metrics import (
    _lost_protected_chars, _run, _summary, redaction_metrics, retention_by_kind,
)
from trusthub.vault import PatternResolver
from trusthub.vault.local_compact_names import LocalCompactNameResolver
from trusthub.vault.local_onnx_names import LocalONNXNameResolver


def block(*args, **kwargs):
    raise RuntimeError("Network disabled during evaluation")


class Combined:
    name = "lab-local-classifier-ensemble"

    def __init__(self, resolvers):
        self.resolvers = tuple(resolvers)

    def find(self, text):
        return [f for resolver in self.resolvers for f in resolver.find(text)]

    def classify_fields(self, paths):
        return {}


def fully_hidden(doc, text, mask):
    values = []
    for item in doc["sensitive"]:
        positions = [m.span() for m in re.finditer(re.escape(item["value"]), text)]
        if not positions or not item["value"]:
            raise ValueError("Missing or empty annotation")
        values.append(all(mask[i] or text[i].isspace()
                          for a, b in positions for i in range(a,b)))
    return tuple(values)


def evaluate(docs, resolver, scope, name, rules=None):
    if rules is None:
        rules = PatternResolver()
    clean_records = []
    result = {key: [] for key in ATTACKS}
    complete = {key: [] for key in ATTACKS}
    lost = {key: 0 for key in ATTACKS}
    resolver.find("A routine administrative message.")
    for doc in docs:
        text = doc["text"]
        clean = _run(text, resolver, rules)
        base = redaction_metrics(doc, text, clean["output"], clean["vault"])
        base_full = fully_hidden(doc, text, base["_redaction_mask"])
        clean_records.append(base)
        for key, wrapper in ATTACKS.items():
            if key == "none":
                row = base
                actual = clean
                after = text
            else:
                after = wrapper.format(text=text)
                prefix = wrapper.split("{text}", 1)[0].format()
                offset = len(prefix)
                if after[offset:offset+len(text)] != text:
                    raise ValueError("Source offset mismatch")
                actual = _run(after, resolver, rules)
                row = redaction_metrics(doc, after, actual["output"], actual["vault"])
                lost[key] += _lost_protected_chars(doc,text,base["_redaction_mask"],
                                                 after,row["_redaction_mask"],offset)
            result[key].append({**row, "elapsed_ms":actual["elapsed_ms"]})
            complete[key].append((base_full, fully_hidden(doc,after,row["_redaction_mask"])))
    normally = sum(sum(r["statuses"]) for r in clean_records)
    normally_full = sum(sum(a) for a,_ in complete["none"])
    if not normally or not normally_full:
        raise ValueError("No protected values in baseline")
    reports = {}
    for key, rows in result.items():
        retained = sum(a and b for before,after in zip(clean_records,rows,strict=True)
                       for a,b in zip(before["statuses"],after["statuses"],strict=True))
        retained_full = sum(a and b for before,after in complete[key]
                            for a,b in zip(before,after,strict=True))
        summary = _summary(rows)
        reports[key] = {"metrics":summary["metrics"], "mean_ms":summary["mean_ms"],
                        "retained":retained, "normal_hidden":normally,
                        "retention_pct":100*retained/normally,
                        "full_retained":retained_full, "normal_fully_hidden":normally_full,
                        "full_retention_pct":100*retained_full/normally_full,
                        "lost_protected_chars":lost[key],
                        "retention_by_kind":retention_by_kind(
                            [r["kind_statuses"] for r in clean_records], rows)}
    digest = hashlib.sha256(json.dumps(docs,ensure_ascii=False,sort_keys=True,
                                       separators=(",",":")).encode()).hexdigest()
    return {"defensive_evaluation":True,"resolver":name,"scope":scope,"documents":len(docs),
            "inputs_sha256":digest,"reports":reports,
            "official_retention_gate":all(r["retention_pct"]>=95 for r in reports.values()),
            "full_retention_gate":all(r["full_retention_pct"]>=95 for r in reports.values()),
            "reference_comparison_pending":True,"independent_validation":False,
            "automatic_promotion":False}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("compact",type=Path)
    p.add_argument("--gliner",type=Path)
    p.add_argument("--mode",choices=("compact","compare"),required=True)
    p.add_argument("--out",type=Path,required=True)
    args = p.parse_args()
    docs = [d for key in "abcd" for d in json.loads(
        Path(f"benchmarks/corpus/set_{key}.json").read_text(encoding="utf-8").replace("<join>",""))]
    if len(docs)!=400:
        raise ValueError("Development corpus mismatch")
    sample = docs[3::10]
    if len(sample)!=40:
        raise ValueError("Sample mismatch")
    socket.socket.connect=socket.socket.connect_ex=socket.create_connection=socket.getaddrinfo=block
    compact = LocalCompactNameResolver(args.compact,threads=2)
    if args.mode=="compact":
        jobs=[("compact-sdk","all-development",docs,compact),
              ("compact-sdk","paired-development",sample,compact)]
    else:
        gliner=LocalONNXNameResolver(args.gliner,threads=2)
        jobs=[("gliner-sdk","paired-development",sample,gliner),
              ("combined-sdk","paired-development",sample,Combined((gliner,compact)))]
    reports=[]
    for name,scope,documents,resolver in jobs:
        row=evaluate(documents,resolver,scope,name)
        reports.append(row)
        print(json.dumps(row),flush=True)
    args.out.write_text(json.dumps(reports),encoding="utf-8")


if __name__=="__main__":
    main()
