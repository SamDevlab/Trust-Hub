"""CP163: refine boundaries from model-supported containing spans.

No name dictionaries, no extra inference, no corpus E. Select on A-C,
then report D as a previously used diagnostic set, not an independent test.
"""
import argparse
import itertools
import json
import re
import socket
from collections import Counter
from pathlib import Path

import numpy as np

from lab_cp147_metric_audit import actual_mask, score_document, selftest
from lab_cp162_calibration import (
    BASE, KINDS, FixedResolver, blocked, decode, infer, verify_artifact,
)
from lab_cp160_direct_ort import DirectEngine
from trusthub.vault import (
    AMOUNT_PATTERNS, DEFAULT_PATTERNS, PatternResolver, SemanticTokenizer, TokenVault,
)

ORIGINAL = (0.4, 0.4, 0, 1.0, 1.0)
CALIBRATED = (0.45, 0.4, 0, 1.0, 1.0)
VARIANTS = [ORIGINAL, CALIBRATED] + [
    (0.45, 0.4, length, floor, ratio)
    for length, floor, ratio in itertools.product((1, 2), (0.25, 0.35), (0.6, 0.8))
]


def refine(offset, matches, scores, config):
    person, org, extension, floor, ratio = config
    spans = decode(offset, matches, scores, (person, org))
    if not extension:
        return spans
    starts = {m.start() + offset: i for i, m in enumerate(matches)}
    ends = {m.end() + offset: i for i, m in enumerate(matches)}
    chosen = sorted((starts[a], ends[b], KINDS.index(k)) for a, b, k in spans)
    # Only expand a selected entity if a containing span of the same type
    # has independent model support. Never consume an adjacent selection.
    for i, (a, b, c) in enumerate(chosen):
        base_score = float(scores[a, b - a, c])
        options = []
        for left in range(max(0, a - extension), a + 1):
            for right in range(b, min(len(matches), b + extension + 1)):
                added = a - left + right - b
                width = right - left
                if not 1 <= added <= extension or width >= scores.shape[1]:
                    continue
                confidence = float(scores[left, width, c])
                if confidence < max(floor, ratio * base_score):
                    continue
                if any(left <= y and x <= right
                       for j, (x, y, _) in enumerate(chosen) if i != j):
                    continue
                options.append((confidence, -added, left, right))
        if options:
            _, _, left, right = max(options)
            chosen[i] = (left, right, c)
    return {(offset + matches[a].start(), offset + matches[b].end(), KINDS[c])
            for a, b, c in chosen}


def coverage(doc, spans, rules):
    vault = TokenVault()
    output = SemanticTokenizer(vault, [rules, FixedResolver(spans)]).tokenize(doc["text"])
    counts = score_document(doc, output, vault)
    mask = actual_mask(doc["text"], output, vault)
    protected = set()
    labels = [item["value"] for item in doc["sensitive"]]
    counts["extra_values"] = sum(not any(v in x or x in v for x in labels)
                                 for _, v in vault.known_values())
    for i, item in enumerate(doc["sensitive"]):
        if item["kind"] not in KINDS:
            continue
        positions = [m.span() for m in re.finditer(re.escape(item["value"]), doc["text"])]
        if positions and all(mask[j] or doc["text"][j].isspace()
                             for a, b in positions for j in range(a, b)):
            protected.add(i)
            counts[item["kind"] + "_full"] += 1
    return counts, protected


def check_refinement():
    matches = list(re.finditer(r"\w+", "Ada North Labs today"))
    scores = np.zeros((4, 3, 2), dtype=np.float32)
    scores[0, 0, 0] = .9
    scores[0, 1, 0] = .6
    scores[2, 0, 1] = .8
    scores[0, 2, 0] = .7  # Would consume a separate selected organization.
    # Base greedy chooses Ada and Labs because they have the highest scores.
    base = refine(0, matches, scores, ORIGINAL)
    assert base == {(0, 3, "PERSON"), (10, 14, "ORG")}
    result = refine(0, matches, scores, (.45, .4, 2, .25, .6))
    assert result == {(0, 9, "PERSON"), (10, 14, "ORG")}
    assert refine(7, matches, scores, ORIGINAL) == {(7, 10, "PERSON"), (17, 21, "ORG")}


def evaluate(engine, sets, variants, rules):
    totals = {v: Counter() for v in variants}
    n = 0
    for s in sets:
        docs = json.loads(Path(f"benchmarks/corpus/set_{s}.json").read_text(
            encoding="utf-8").replace("<join>", ""))
        for doc in docs:
            chunks = infer(engine, doc["text"])
            baseline = None
            for config in variants:
                spans = set()
                for offset, matches, scores in chunks:
                    spans.update(refine(offset, matches, scores, config))
                counts, protected = coverage(doc, spans, rules)
                if config == ORIGINAL:
                    baseline = protected
                if baseline is None:
                    raise ValueError("Baseline must be first")
                counts["lost_baseline_labels"] = len(baseline - protected)
                counts["recovered_labels"] = len(protected - baseline)
                totals[config].update(counts)
            n += 1
    return totals, n


def eligible(m, base):
    return (m["lost_baseline_labels"] == 0
            and m["legacy_hidden"] >= base["legacy_hidden"]
            and all(m[k] <= base[k] for k in
                    ("extra_values", "extra_nonspace_chars", "changed_clean_docs")))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("artifact", type=Path)
    args = p.parse_args()
    selftest()
    check_refinement()
    verify_artifact(args.artifact)
    socket.socket.connect = socket.socket.connect_ex = socket.create_connection = blocked
    engine = DirectEngine(args.artifact, threads=2)
    rules = PatternResolver(DEFAULT_PATTERNS + AMOUNT_PATTERNS, strict=True)
    train, n = evaluate(engine, "abc", VARIANTS, rules)
    candidates = [v for v in VARIANTS if eligible(train[v], train[ORIGINAL])]
    chosen = min(candidates, key=lambda v: (
        -train[v]["fully_hidden"], train[v]["extra_values"],
        train[v]["extra_nonspace_chars"], v[2], v))
    print(json.dumps({"development_docs": n, "selected": chosen,
        "variants": [{"config": v, "metrics": dict(train[v]),
                      "eligible": v in candidates} for v in VARIANTS]}), flush=True)
    check, m = evaluate(engine, "d", list(dict.fromkeys((ORIGINAL, chosen))), rules)
    base = train[ORIGINAL] + check[ORIGINAL]
    if n + m != 400 or any(base[k] != v for k, v in
        {"total": 661, "fully_hidden": 637, "legacy_hidden": 652,
         "extra_values": 1073, "extra_nonspace_chars": 8899}.items()):
        raise ValueError("CP161 baseline mismatch")
    print(json.dumps({"diagnostic_docs": m, "baseline": dict(check[ORIGINAL]),
        "candidate": dict(check[chosen]),
        "diagnostic_gate": eligible(check[chosen], check[ORIGINAL]),
        "independent_holdout": False}), flush=True)


if __name__ == "__main__":
    main()
