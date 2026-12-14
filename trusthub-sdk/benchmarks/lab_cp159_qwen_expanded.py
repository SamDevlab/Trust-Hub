"""Expanded paired development pilot, not full qualification.
Three predeclared disjoint shards from D, excluding the previous four indices. Never read E.
No document content is logged. Any refusal invalidates the aggregate.
"""
import argparse
import json
import os
import signal
import socket
import statistics
import time
from collections import Counter
from pathlib import Path

from trusthub.vault import (
    AMOUNT_PATTERNS, DEFAULT_PATTERNS, LocalModelResolver,
    PatternResolver, SemanticTokenizer, TokenVault,
)
from lab_cp147_metric_audit import score_document, selftest

SHARDS = {n: tuple(range(n, 80, 20)) for n in (5, 10, 15)}


def limit(signum, frame):
    raise TimeoutError("Pilot document exceeded allotted runtime")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("backend", choices=("qwen", "onnx"))
    parser.add_argument("--shard", type=int, choices=tuple(SHARDS), required=True)
    args = parser.parse_args()
    indices = SHARDS[args.shard]
    selftest()
    docs = json.loads(Path("benchmarks/corpus/set_d.json").read_text(
        encoding="utf-8").replace("<join>", ""))
    assert len(docs) == 80
    rules = PatternResolver(DEFAULT_PATTERNS + AMOUNT_PATTERNS, strict=True)
    if args.backend == "qwen":
        resolver = LocalModelResolver("qwen2.5:7b", timeout=180)
    else:
        import torch
        from trusthub.vault.onnx_names import ONNXNameResolver
        from lab_cp150_onnx_runtime import block_network, manifest
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        socket.socket.connect = block_network
        socket.socket.connect_ex = block_network
        socket.create_connection = block_network
        target = Path(os.environ["PILOT_ARTIFACT"]) / "ort-embedding16"
        assert manifest(target) == json.loads((target / "sha256.json").read_text())
        resolver = ONNXNameResolver(target, threads=2)
    counts, timings, extra = Counter(), [], 0
    signal.signal(signal.SIGALRM, limit)
    for i in indices:
        doc = docs[i]
        vault = TokenVault()
        started = time.perf_counter()
        print(json.dumps({"starting_index": i, "backend": args.backend}), flush=True)
        signal.alarm(360)
        try:
            output = SemanticTokenizer(vault, [rules, resolver]).tokenize(doc["text"])
        finally:
            signal.alarm(0)
        ms = (time.perf_counter() - started) * 1000
        timings.append(ms)
        row = score_document(doc, output, vault)
        labels = [item["value"] for item in doc["sensitive"]]
        false_hits = sum(not any(v in label or label in v for label in labels)
                         for _, v in vault.known_values())
        counts.update(row)
        extra += false_hits
        print(json.dumps({"index": i, "backend": args.backend, "ms": round(ms, 3),
                          "extra_values": false_hits, "metrics": row}), flush=True)
    print(json.dumps({"pilot_complete": True, "backend": args.backend,
                      "indices": indices, "extra_values": extra,
                      "metrics": dict(counts), "mean_ms": round(statistics.mean(timings), 3)}),
          flush=True)


if __name__ == "__main__":
    main()
