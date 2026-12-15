"""CP169: compare graph optimization levels with a fixed quality gate.

Use separate processes, fixed CPU threads, and repeated same-runner baselines.
Only A-D; results are not independent validation.
"""
import argparse
import hashlib
import json
import os
import platform
import resource
import socket
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import onnxruntime as ort

from lab_cp147_metric_audit import score_document
from lab_cp162_calibration import FixedResolver, blocked, verify_artifact
from lab_cp163_span_refinement import refine
from lab_cp160_direct_ort import DirectEngine, _windows
from trusthub.vault import (
    AMOUNT_PATTERNS, DEFAULT_PATTERNS, PatternResolver, SemanticTokenizer, TokenVault,
)

CONFIG = (0.45, 0.4, 1, 0.25, 0.8)


def now():
    return time.perf_counter_ns()


def detect(engine, text):
    times = Counter()
    spans = set()
    start = now()
    chunks = list(_windows(text))
    times["window"] += now() - start
    for offset, chunk in chunks:
        start = now()
        matches, feed = engine.feed(chunk)
        times["preprocess"] += now() - start
        if feed is None:
            continue
        start = now()
        logits = engine.session.run(["logits"], feed)[0]
        times["onnx"] += now() - start
        start = now()
        if logits.shape != (1, len(matches), engine.width, 2) or not np.isfinite(logits).all():
            raise ValueError("Unexpected logits")
        scores = 1 / (1 + np.exp(-np.clip(logits[0], -80, 80)))
        spans.update(refine(offset, matches, scores, CONFIG))
        times["decode"] += now() - start
    return spans, times


def summarize(values):
    return {"mean_ms": round(statistics.mean(values), 3),
            "p50_ms": round(statistics.median(values), 3),
            "p95_ms": round(statistics.quantiles(values, n=100)[94], 3),
            "p99_ms": round(statistics.quantiles(values, n=100)[98], 3)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("artifact", type=Path)
    p.add_argument("--threads", type=int, choices=(1, 2, 4), required=True)
    p.add_argument('--graph', choices=('all', 'extended', 'basic', 'disabled'), required=True)
    p.add_argument('--experimental', action='store_true')
    args = p.parse_args()
    verify_artifact(args.artifact)
    socket.socket.connect = socket.socket.connect_ex = socket.create_connection = blocked
    # Intercept the single session creation rather than loading a second model.
    original_session = ort.InferenceSession
    levels = {
        "all": ort.GraphOptimizationLevel.ORT_ENABLE_ALL,
        "extended": ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED,
        "basic": ort.GraphOptimizationLevel.ORT_ENABLE_BASIC,
        "disabled": ort.GraphOptimizationLevel.ORT_DISABLE_ALL,
    }
    def create_session(*a, **kw):
        kw["sess_options"].graph_optimization_level = levels[args.graph]
        return original_session(*a, **kw)
    ort.InferenceSession = create_session
    try:
        start = now()
        engine = DirectEngine(args.artifact, threads=args.threads)
        load_ms = (now() - start) / 1e6
    finally:
        ort.InferenceSession = original_session
    rules = PatternResolver(DEFAULT_PATTERNS + AMOUNT_PATTERNS, strict=True)
    warmup = "Amelia Finch works at Northwind Robotics in London."
    for _ in range(3):
        spans, _ = detect(engine, warmup)
        vault = TokenVault()
        SemanticTokenizer(vault, [rules, FixedResolver(spans)]).tokenize(warmup)
    totals = Counter()
    stages = defaultdict(list)
    digest = hashlib.sha256()
    documents = 0
    for s in "abcd":
        docs = json.loads(Path(f"benchmarks/corpus/set_{s}.json").read_text(
            encoding="utf-8").replace("<join>", ""))
        for doc in docs:
            start = now()
            spans, times = detect(engine, doc["text"])
            vault_start = now()
            vault = TokenVault()
            output = SemanticTokenizer(vault, [rules, FixedResolver(spans)]).tokenize(doc["text"])
            times["vault"] += now() - vault_start
            times["end_to_end"] = now() - start
            for k in ("window", "preprocess", "onnx", "decode", "vault", "end_to_end"):
                stages[k].append(times[k] / 1e6)
            digest.update(json.dumps(sorted(spans), separators=(",", ":")).encode()+b"\n")
            totals.update(score_document(doc, output, vault))
            labels = [x["value"] for x in doc["sensitive"]]
            totals["extra_values"] += sum(not any(v in x or x in v for x in labels)
                                          for _, v in vault.known_values())
            documents += 1
    expected = "92181f7e776c61fc45109448cfdd08602033a5cf1af341b5916fb27765214bb6"
    parity = documents == 400 and digest.hexdigest() == expected and all(
        totals[k] == v for k, v in {"total": 661, "fully_hidden": 638,
        "extra_values": 1064, "extra_nonspace_chars": 8876}.items())
    if args.graph == "all" and not parity and not args.experimental:
        raise ValueError("CP163 baseline mismatch")
    print(json.dumps({"graph": args.graph, "exact_parity": parity, "threads": args.threads, "documents": documents,
        "platform": platform.machine(), "logical_cpus": os.cpu_count(),
        "load_ms": round(load_ms, 3),
        "peak_rss_mib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024, 2),
        "findings_sha256": digest.hexdigest(), "metrics": dict(totals),
        "stages": {k: summarize(v) for k, v in stages.items()}}), flush=True)


if __name__ == "__main__":
    main()
