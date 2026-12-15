"""CP162: per-category threshold calibration on A-C, diagnostic check on D.

Run each document through ONNX once, then reuse logits in memory only.
No text or entity values are emitted. No set E access.
D has been used in earlier experiments and is not an independent holdout.
"""
import argparse
import hashlib
import itertools
import json
import re
import socket
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from lab_cp147_metric_audit import actual_mask, score_document, selftest
from lab_cp160_direct_ort import DirectEngine, LABELS, _windows
from trusthub.vault import (
    AMOUNT_PATTERNS, DEFAULT_PATTERNS, PatternResolver, SemanticTokenizer, TokenVault,
)
from trusthub.vault.resolvers import Finding

BASE = (0.4, 0.4)
GRID = (0.30, 0.35, 0.40, 0.45, 0.50)
KINDS = ("PERSON", "ORG")


def blocked(*args, **kwargs):
    raise RuntimeError("Network disabled during inference")


def decode(offset, matches, scores, thresholds):
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite score")
    candidates = []
    n = len(matches)
    for a, w, c in np.argwhere(scores > np.asarray(thresholds, dtype=scores.dtype)):
        a, w, c = map(int, (a, w, c))
        b = a + w
        if b < n:
            candidates.append((float(scores[a, w, c]), a, b, c))
    selected = []
    for _, a, b, c in sorted(candidates, key=lambda row: -row[0]):
        if not any(a <= y and x <= b for x, y, _ in selected):
            selected.append((a, b, c))
    return {(offset + matches[a].start(), offset + matches[b].end(), KINDS[c])
            for a, b, c in selected}


class FixedResolver:
    name = "lab-direct-ort"

    def __init__(self, spans):
        self.spans = spans

    def find(self, text):
        return [Finding(a, b, k, self.name) for a, b, k in sorted(self.spans)]

    def classify_fields(self, paths):
        return {}


def infer(engine, text):
    chunks = []
    for offset, part in _windows(text):
        matches, feed = engine.feed(part)
        if feed is None:
            continue
        logits = engine.session.run(["logits"], feed)[0]
        if logits.shape != (1, len(matches), engine.width, 2):
            raise ValueError("Unexpected model output shape")
        if not np.isfinite(logits).all():
            raise ValueError("Non-finite logits")
        scores = 1 / (1 + np.exp(-np.clip(logits[0], -80, 80)))
        chunks.append((offset, matches, scores))
    return chunks


def evaluate(doc, chunks, thresholds, rules):
    spans = set()
    for offset, matches, scores in chunks:
        spans.update(decode(offset, matches, scores, thresholds))
    vault = TokenVault()
    output = SemanticTokenizer(vault, [rules, FixedResolver(spans)]).tokenize(doc["text"])
    counts = score_document(doc, output, vault)
    mask = actual_mask(doc["text"], output, vault)
    labels = [item["value"] for item in doc["sensitive"]]
    counts["extra_values"] = sum(not any(v in label or label in v for label in labels)
                                 for _, v in vault.known_values())
    for item in doc["sensitive"]:
        kind = item["kind"]
        if kind not in KINDS:
            continue
        counts[kind + "_total"] += 1
        positions = [m.span() for m in re.finditer(re.escape(item["value"]), doc["text"])]
        if not positions:
            counts[kind + "_unmatched"] += 1
            continue
        covered = [bool(mask[i]) for a, b in positions for i in range(a, b)
                   if not doc["text"][i].isspace()]
        if covered and all(covered):
            counts[kind + "_full"] += 1
        elif any(covered):
            counts[kind + "_partial"] += 1
        else:
            counts[kind + "_missed"] += 1
    return counts, spans


def verify_artifact(root):
    expected = json.loads((root / "sha256.json").read_text())
    actual = {}
    for path in root.rglob("*"):
        if path.is_file() and path.name != "sha256.json":
            with path.open("rb") as stream:
                actual[str(path.relative_to(root))] = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise ValueError("Artifact digest mismatch")


def choose(totals):
    base = totals[BASE]
    eligible = [
        pair for pair, m in totals.items()
        if all(m[k] >= base[k] for k in
               ("fully_hidden", "legacy_hidden", "PERSON_full", "ORG_full"))
        and all(m[k] <= base[k] for k in
                ("extra_values", "extra_nonspace_chars", "changed_clean_docs"))
    ]
    return min(eligible, key=lambda pair: (
        -totals[pair]["fully_hidden"],
        totals[pair]["extra_values"],
        totals[pair]["extra_nonspace_chars"],
        sum(abs(x - 0.4) for x in pair),
        pair,
    ))


def run_set(engine, sets, pairs, rules):
    totals = {pair: Counter() for pair in pairs}
    digest = hashlib.sha256()
    failures = []
    n = 0
    for s in sets:
        docs = json.loads(Path(f"benchmarks/corpus/set_{s}.json").read_text(
            encoding="utf-8").replace("<join>", ""))
        for index, doc in enumerate(docs):
            chunks = infer(engine, doc["text"])
            for pair in pairs:
                counts, spans = evaluate(doc, chunks, pair, rules)
                totals[pair].update(counts)
                if pair == BASE:
                    digest.update(json.dumps(sorted(spans), separators=(",", ":")).encode()+b"\n")
                    if counts["fully_hidden"] < counts["total"]:
                        failures.append({"set": s, "index": index,
                            "PERSON_partial": counts["PERSON_partial"],
                            "PERSON_missed": counts["PERSON_missed"],
                            "ORG_partial": counts["ORG_partial"],
                            "ORG_missed": counts["ORG_missed"],
                            "unmatched": counts["unmatched_labels"]})
            n += 1
    return totals, n, failures


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("artifact", type=Path)
    args = parser.parse_args()
    selftest()
    verify_artifact(args.artifact)
    socket.socket.connect = socket.socket.connect_ex = socket.create_connection = blocked
    engine = DirectEngine(args.artifact, threads=2)
    rules = PatternResolver(DEFAULT_PATTERNS + AMOUNT_PATTERNS, strict=True)
    pairs = list(itertools.product(GRID, repeat=2))
    train, n_train, failures = run_set(engine, "abc", pairs, rules)
    chosen = choose(train)
    print(json.dumps({"selection": chosen, "development_docs": n_train,
                      "grid": [{"thresholds": pair, "metrics": dict(train[pair])}
                               for pair in pairs]}), flush=True)
    check, n_check, diagnostic_failures = run_set(
        engine, "d", list(dict.fromkeys((BASE, chosen))), rules)
    baseline = train[BASE] + check[BASE]
    if n_train + n_check != 400 or any(baseline[k] != v for k, v in
        {"total": 661, "fully_hidden": 637, "legacy_hidden": 652,
         "extra_values": 1073, "extra_nonspace_chars": 8899}.items()):
        raise ValueError("CP161 baseline mismatch")
    if any(name in sys.modules for name in ("torch", "transformers", "gliner")):
        raise ValueError("Unexpected heavyweight runtime")
    print(json.dumps({"diagnostic_docs": n_check, "baseline": dict(check[BASE]),
        "candidate": dict(check[chosen]), "baseline_failures_abc": failures,
        "baseline_failures_d": diagnostic_failures,
        "baseline_reproduced": True, "independent_holdout": False}), flush=True)


if __name__ == "__main__":
    main()
