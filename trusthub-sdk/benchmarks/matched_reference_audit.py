"""CP200: fixed input-matched normal-case audit for issue 10.

Score frozen candidates on the same ten four-document shards as CP197.
This is a comparison only, not a selection or tuning stage.
"""
import argparse
import hashlib
import json
import socket
from collections import Counter
from pathlib import Path

from lab_defensive_metrics import _run, _summary, redaction_metrics
from local_compact_names import REFERENCE, load
from trusthub.vault import AMOUNT_PATTERNS, DEFAULT_PATTERNS, PatternResolver
from trusthub.vault.local_compact_names import LocalCompactNameResolver
from trusthub.vault.local_onnx_names import LocalONNXNameResolver

POLICIES = {
    "default": lambda: PatternResolver(),
    "strict": lambda: PatternResolver(strict=True),
    "strict-amount": lambda: PatternResolver(DEFAULT_PATTERNS + AMOUNT_PATTERNS, strict=True),
}


def blocked(*args, **kwargs):
    raise RuntimeError("Network disabled during inference")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("artifact", type=Path)
    p.add_argument("--model", choices=("compact", "gliner"), required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    docs = load("abcd")
    if len(docs) != 400:
        raise ValueError("Development corpus mismatch")
    socket.socket.connect = socket.socket.connect_ex = socket.create_connection = socket.getaddrinfo = blocked
    resolver = (LocalCompactNameResolver if args.model == "compact" else LocalONNXNameResolver)(
        args.artifact, threads=2
    )
    resolver.find("Routine administrative note.")
    reports = []
    for policy, factory in POLICIES.items():
        rules = factory()
        for shard, expected, *_ in REFERENCE:
            subset = docs[shard::100]
            digest = hashlib.sha256(json.dumps(subset, ensure_ascii=False, sort_keys=True,
                                               separators=(",", ":")).encode()).hexdigest()
            if digest != expected or len(subset) != 4:
                raise ValueError("Reference input mismatch")
            rows = []
            kinds = {}
            for doc in subset:
                result = _run(doc["text"], resolver, rules)
                metrics = redaction_metrics(doc, doc["text"], result["output"], result["vault"])
                rows.append({**metrics, "elapsed_ms": result["elapsed_ms"]})
                for kind, hidden in metrics["kind_statuses"]:
                    k = kinds.setdefault(kind, Counter())
                    k["total"] += 1
                    k["hidden"] += int(hidden)
            report = {
                "cp200_candidate": True, "model": args.model, "policy": policy,
                "shard": shard, "inputs_sha256": digest, **_summary(rows),
                "by_kind": {k: dict(v) for k, v in kinds.items()},
                "independent_validation": False, "automatic_promotion": False,
            }
            reports.append(report)
            print(json.dumps(report), flush=True)
    args.out.write_text(json.dumps(reports), encoding="utf-8")


if __name__ == "__main__":
    main()
