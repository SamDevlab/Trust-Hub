"""CP173: regression of the Unicode shadow-view on ordinary A-D documents.

Measure original coverage, candidate coverage and elapsed time without
emitting text. No set E and no automatic promotion. Unsupported mapping
fails closed in the experiment rather than emitting partial results.
"""
import argparse
import json
import socket
import statistics
import time
from collections import Counter
from pathlib import Path

from lab_cp162_calibration import blocked, verify_artifact
from lab_cp172_unicode_robustness import detect, metrics, normalized_view, project, selfcheck
from lab_cp160_direct_ort import DirectEngine
from trusthub.vault import AMOUNT_PATTERNS, DEFAULT_PATTERNS, PatternResolver


def main():
    p = argparse.ArgumentParser()
    p.add_argument("artifact", type=Path)
    args = p.parse_args()
    selfcheck()
    verify_artifact(args.artifact)
    socket.socket.connect = socket.socket.connect_ex = socket.create_connection = blocked
    engine = DirectEngine(args.artifact, threads=2)
    rules = PatternResolver(DEFAULT_PATTERNS + AMOUNT_PATTERNS, strict=True)
    base_total, candidate_total, deltas = Counter(), Counter(), Counter()
    original_times, candidate_times = [], []
    for s in "abcd":
        docs = json.loads(Path(f"benchmarks/corpus/set_{s}.json").read_text(
            encoding="utf-8").replace("<join>", ""))
        for doc in docs:
            text = doc["text"]
            t = time.perf_counter()
            raw = detect(engine, text)
            baseline_inference_ms = (time.perf_counter()-t)*1000
            t = time.perf_counter()
            base, old_mask, old_labels, gold = metrics(doc, rules, raw)
            base_render_ms = (time.perf_counter()-t)*1000
            t = time.perf_counter()
            norm, mapping = normalized_view(text)
            union = set(raw)
            if norm != text:
                deltas["normalized_documents"] += 1
                for a,b,k in detect(engine,norm):
                    x,y = project(mapping,a,b)
                    union.add((x,y,k))
            additional_ms = (time.perf_counter()-t)*1000
            t = time.perf_counter()
            new, new_mask, new_labels, _ = metrics(doc, rules, union)
            new_render_ms = (time.perf_counter()-t)*1000
            original_times.append(baseline_inference_ms + base_render_ms)
            candidate_times.append(baseline_inference_ms + additional_ms + new_render_ms)
            base_total.update(base)
            candidate_total.update(new)
            deltas["lost_gold_chars"] += sum(
                bool(g and b and not a and not c.isspace())
                for g,b,a,c in zip(gold,old_mask,new_mask,text,strict=True))
            deltas["lost_labels"] += len(old_labels-new_labels)
            deltas["recovered_labels"] += len(new_labels-old_labels)
            deltas["documents"] += 1
    if deltas["documents"] != 400 or any(base_total[k] != v for k,v in
            {"total":661,"fully_hidden":638,"extra_nonspace_chars":8876}.items()):
        raise ValueError("CP163 baseline mismatch")
    # Diagnostic timing includes metric calculation and is not production latency.
    def summary(values):
        return {"mean_ms":round(statistics.mean(values),3),
                "p95_ms":round(statistics.quantiles(values,n=100)[94],3)}
    gate = (deltas["lost_gold_chars"] == 0 and deltas["lost_labels"] == 0
            and candidate_total["fully_hidden"] >= base_total["fully_hidden"]
            and candidate_total["extra_nonspace_chars"] <= base_total["extra_nonspace_chars"]
            and candidate_total["changed_clean_docs"] <= base_total["changed_clean_docs"])
    print(json.dumps({"ordinary_unicode_regression":True,"baseline":dict(base_total),
        "candidate":dict(candidate_total),"changes":dict(deltas),"baseline_timing":summary(original_times),
        "candidate_timing":summary(candidate_times),"includes_metric_overhead":True,
        "diagnostic_gate":gate,"automatic_promotion":False}),flush=True)


if __name__ == "__main__":
    main()
