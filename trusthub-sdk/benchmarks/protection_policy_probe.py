"""Compare fixed protection policies with the upstream defensive suite.

No changes to published test cases, model thresholds or SDK defaults.
All A-D results are development evidence. Reference comparison is separate.
"""
import argparse
import json
import socket
from pathlib import Path

from defensive_resolver_eval import evaluate, block
from local_compact_names import load
from trusthub.vault import AMOUNT_PATTERNS, DEFAULT_PATTERNS, PatternResolver
from trusthub.vault.local_compact_names import LocalCompactNameResolver
from trusthub.vault.local_onnx_names import LocalONNXNameResolver

POLICIES = {
    "default": lambda: PatternResolver(),
    "strict": lambda: PatternResolver(strict=True),
    "strict-amount": lambda: PatternResolver(DEFAULT_PATTERNS + AMOUNT_PATTERNS, strict=True),
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("artifact", type=Path)
    p.add_argument("--model", choices=("compact", "gliner"), required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    docs = load("abcd")
    if len(docs) != 400:
        raise ValueError("Corpus mismatch")
    socket.socket.connect = socket.socket.connect_ex = socket.create_connection = socket.getaddrinfo = block
    resolver = (LocalCompactNameResolver if a.model == "compact" else LocalONNXNameResolver)(
        a.artifact, threads=2
    )
    reports = []
    # Run each predeclared policy; no selection based on the reference sample.
    # All 400 documents are tested, with the exact fixed 40 reported separately.
    for policy in ("strict", "strict-amount"):
        for scope, subset in (("paired-development", docs[3::10]), ("all-development", docs)):
            row = evaluate(subset, resolver, scope, a.model, rules=POLICIES[policy]())
            row["policy"] = policy
            row["reference_policy"] = "default (upstream official suite); strict-amount supplementary"
            row["automatic_promotion"] = False
            reports.append(row)
            print(json.dumps(row), flush=True)
            a.out.write_text(json.dumps(reports), encoding="utf-8")


if __name__ == "__main__":
    main()
