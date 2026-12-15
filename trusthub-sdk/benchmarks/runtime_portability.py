"""Compare precision/kernel effects across OS and CPU on A-C only.

Keep decoder fixed. No fitting on the prior Qwen sample or set E.
Report only aggregate metrics and per-document digests of synthetic
findings, tokenization and centered logits. No text or labels in reports.
"""
import argparse
import hashlib
import json
import os
import platform
import socket
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

from local_compact_names import blocked, evaluate, load
from trusthub.vault import AMOUNT_PATTERNS, DEFAULT_PATTERNS, PatternResolver
from trusthub.vault import local_compact_names as model

FP32_HASH = "f730a12d6220f101ed0766235790a014aaf30e61c8879e6ccf6f82a6302b60e6"


def digest(value):
    return hashlib.sha256(json.dumps(value, separators=(",", ":"), sort_keys=True,
                                    ensure_ascii=False).encode()).hexdigest()


def prepare_session(root, mode, threads):
    # Lab only: the existing pinned INT8 artifact is always verified.
    model._verify_artifact(root)
    orig = ort.InferenceSession
    fp32 = root / "onnx/model.onnx"
    if mode == "fp32":
        with fp32.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != FP32_HASH:
                raise ValueError("Unexpected FP32 weights")

    def create(path, **kwargs):
        opts = kwargs["sess_options"]
        opts.use_deterministic_compute = True
        if mode == "basic":
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        if mode == "fp32":
            path = str(fp32)
        return orig(path, **kwargs)

    ort.InferenceSession = create
    try:
        return model.LocalCompactNameResolver(root, threads=threads)
    finally:
        ort.InferenceSession = orig


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--mode", choices=("int8", "basic", "fp32"), required=True)
    args = p.parse_args()
    docs = load("abc")
    if len(docs) != 320:
        raise ValueError("Development corpus mismatch")
    socket.socket.connect = socket.socket.connect_ex = socket.create_connection = blocked
    resolver = prepare_session(args.root, args.mode, args.threads)
    resolver.find("A routine administrative message.")
    rules = PatternResolver(DEFAULT_PATTERNS + AMOUNT_PATTERNS, strict=True)
    result = evaluate(resolver, rules, docs)
    rows = []
    for doc in docs:
        chunks = resolver._engine.infer(doc["text"])
        spans = sorted({s for chunk in chunks for s in model.consensus(doc["text"], chunk, model.CONFIG)})
        offsets = [[(a,b,w) for a,b,w,_ in chunk] for chunk in chunks]
        logits = [[np.round(e-e[0], 4).tolist() for _,_,_,e in chunk] for chunk in chunks]
        rows.append({"input":digest(doc), "offsets":digest(offsets),
                     "logits":digest(logits), "findings":digest(spans)})
    report = {"runtime_portability":True, "mode":args.mode, "os":platform.system(),
              "machine":platform.machine(),"cpu":platform.processor(),
              "logical_cpus":os.cpu_count(),"ort":ort.__version__,"numpy":np.__version__,
              "threads":args.threads,"metrics":result["metrics"],
              "mean_ms":result["mean_ms"],"p95_ms":result["p95_ms"],
              "input_digest":digest([r["input"] for r in rows]),
              "findings_digest":digest([r["findings"] for r in rows]),
              "rows":rows,"automatic_promotion":False}
    args.out.write_text(json.dumps(report), encoding="utf-8")
    print(json.dumps({k:v for k,v in report.items() if k!="rows"}),flush=True)


if __name__=="__main__":
    main()
