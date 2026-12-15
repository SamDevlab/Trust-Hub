"""CP177: paired Qwen/CP174 development qualification, never corpus E.

Fixed interleaved shards cover A-D; only aggregate counts and input hashes
are emitted. Refusals are failures, not removed from the denominator.
"""
import argparse
import hashlib
import json
import signal
import socket
import statistics
import time
from collections import Counter
from pathlib import Path

from lab_cp147_metric_audit import score_document
from lab_cp162_calibration import blocked
from sensitive_values import measure
from trusthub.vault import (
    AMOUNT_PATTERNS, DEFAULT_PATTERNS, LocalModelResolver,
    PatternResolver, SemanticTokenizer, TokenVault,
)


def timeout(signum, frame):
    raise TimeoutError("Reference document timed out")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("backend", choices=("qwen", "onnx"))
    p.add_argument("--shard", type=int, required=True)
    p.add_argument("--artifact", type=Path)
    p.add_argument("--stride", type=int, default=100)
    args = p.parse_args()
    if not 0 <= args.shard < args.stride or args.stride < 1:
        raise ValueError("Invalid shard")
    docs = [d for s in "abcd" for d in json.loads(
        Path(f"benchmarks/corpus/set_{s}.json").read_text(
            encoding="utf-8").replace("<join>", ""))]
    if len(docs) != 400:
        raise ValueError("Unexpected corpus size")
    # A fixed partition covers the entire corpus if all stride shards are run.
    docs = docs[args.shard::args.stride]
    if not docs:
        raise ValueError("Empty shard")
    digest = hashlib.sha256(json.dumps(docs, ensure_ascii=False, sort_keys=True,
        separators=(",", ":")).encode()).hexdigest()
    if args.backend == "qwen":
        resolver = LocalModelResolver("qwen2.5:7b", timeout=300)
    else:
        from lab_cp174_consolidated_resolver import ConsolidatedResolver
        if args.artifact is None:
            raise ValueError("Missing artifact")
        socket.socket.connect = socket.socket.connect_ex = socket.create_connection = blocked
        resolver = ConsolidatedResolver(args.artifact)
    rules = PatternResolver(DEFAULT_PATTERNS + AMOUNT_PATTERNS, strict=True)
    counts = Counter()
    timings = []
    cache = {}
    class Replay:
        name = resolver.name
        def find(self, text):
            return cache[text]
        def classify_fields(self, paths):
            return {}
    replay = Replay()
    signal.signal(signal.SIGALRM, timeout)
    for doc in docs:
        signal.alarm(400)
        try:
            start = time.perf_counter()
            vault = TokenVault()
            # Record exactly the findings returned for this document.
            cache[doc["text"]] = tuple(resolver.find(doc["text"]))
            output = SemanticTokenizer(vault, [rules, replay]).tokenize(doc["text"])
            timings.append((time.perf_counter()-start)*1000)
            counts.update(score_document(doc, output, vault))
            labels = [v["value"] for v in doc["sensitive"]]
            counts["official_extra_values"] += sum(
                not any(v in label or label in v for label in labels)
                for _,v in vault.known_values())
        finally:
            signal.alarm(0)
    official = measure(docs, [rules, replay])
    if official["stopped_by_an_error"] or official["hidden_needlessly"] != counts["official_extra_values"]:
        raise ValueError("Official metric mismatch")
    counts["official_all_hidden"] = official["hidden"]
    counts["official_all_total"] = official["sensitive_values"]
    print(json.dumps({"paired_qualification":True, "backend":args.backend,
        "shard":args.shard,"stride":args.stride,"documents":len(docs),
        "inputs_sha256":digest,"metrics":dict(counts),
        "mean_ms":statistics.mean(timings),
        "official_metric_replayed":True,"independent_holdout":False}),flush=True)


if __name__ == "__main__":
    main()
