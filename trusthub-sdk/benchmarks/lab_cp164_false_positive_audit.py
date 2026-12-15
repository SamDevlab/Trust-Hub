"""CP164: attribute excess redaction and evaluate confidence filters.

All experiments use A-C for selection and D for a reused diagnostic check.
No names lists, no additional model inference, no set E, no raw text logs.
"""
import argparse
import itertools
import json
import re
import socket
from collections import Counter
from pathlib import Path

from lab_cp147_metric_audit import actual_mask, score_document, selftest
from lab_cp162_calibration import KINDS, FixedResolver, blocked, infer, verify_artifact
from lab_cp163_span_refinement import refine
from lab_cp160_direct_ort import DirectEngine
from trusthub.vault import (
    AMOUNT_PATTERNS, DEFAULT_PATTERNS, PatternResolver, SemanticTokenizer, TokenVault,
)

REFINED = (0.45, 0.4, 1, 0.25, 0.8)
BASE = (0.0, 0.0, False)
GRID = [BASE] + [
    (p, o, lower_only)
    for p, o, lower_only in itertools.product((0.0, 0.6, 0.75),
                                              (0.0, 0.6, 0.75), (False, True))
    if p or o
]


def filtered(offset, matches, scores, config):
    spans = refine(offset, matches, scores, REFINED)
    starts = {offset + m.start(): i for i, m in enumerate(matches)}
    ends = {offset + m.end(): i for i, m in enumerate(matches)}
    person, org, lower_only = config
    result = set()
    for a, b, k in spans:
        i, j = starts[a], ends[b]
        limit = person if k == "PERSON" else org
        # Multi-token entities are never removed by this experiment.
        if i == j and (not lower_only or matches[i].group().islower()):
            if float(scores[i, 0, KINDS.index(k)]) < limit:
                continue
        result.add((a, b, k))
    return result


def evaluate(doc, resolvers):
    vault = TokenVault()
    output = SemanticTokenizer(vault, resolvers).tokenize(doc["text"])
    m = score_document(doc, output, vault)
    mask = actual_mask(doc["text"], output, vault)
    labels = [item["value"] for item in doc["sensitive"]]
    m["extra_values"] = sum(not any(v in x or x in v for x in labels)
                            for _, v in vault.known_values())
    return m, mask


def gold_mask(doc):
    text = doc["text"]
    gold = bytearray(len(text))
    for item in doc["sensitive"]:
        value = item["value"]
        if not value:
            raise ValueError("Empty label")
        for match in re.finditer(re.escape(value), text):
            a, b = match.span()
            gold[a:b] = bytes([1]) * (b - a)
    return gold


def attribution(text, gold, combined, rules, model):
    c = Counter()
    for i, ch in enumerate(text):
        if gold[i] or ch.isspace() or not combined[i]:
            continue
        source = ("both" if rules[i] and model[i] else
                  "rules_only" if rules[i] else
                  "model_only" if model[i] else "interaction_only")
        c[source] += 1
    return c


def run(engine, sets, configs, rules):
    totals = {c: Counter() for c in configs}
    origins = Counter()
    n = 0
    for s in sets:
        docs = json.loads(Path(f"benchmarks/corpus/set_{s}.json").read_text(
            encoding="utf-8").replace("<join>", ""))
        for doc in docs:
            chunks = infer(engine, doc["text"])
            gold = gold_mask(doc)
            base_mask = None
            for config in configs:
                spans = set()
                for offset, matches, scores in chunks:
                    spans.update(filtered(offset, matches, scores, config))
                resolver = FixedResolver(spans)
                counts, mask = evaluate(doc, [rules, resolver])
                if config == BASE:
                    base_mask = mask
                    _, rule_mask = evaluate(doc, [rules])
                    _, model_mask = evaluate(doc, [resolver])
                    origins.update(attribution(doc["text"], gold, mask, rule_mask, model_mask))
                if base_mask is None:
                    raise ValueError("Baseline must be first")
                # Stronger than preserving only fully protected name counts:
                # no previously covered annotated nonspace character may be lost,
                # including sensitive categories other than PERSON and ORG.
                counts["lost_gold_chars"] = sum(
                    bool(g and b and not a and not ch.isspace())
                    for g, b, a, ch in zip(gold, base_mask, mask, doc["text"]))
                totals[config].update(counts)
            n += 1
    if sum(origins.values()) != totals[BASE]["extra_nonspace_chars"]:
        raise ValueError("Attribution accounting mismatch")
    return totals, origins, n


def eligible(m, base):
    return m["lost_gold_chars"] == 0 and all(
        m[k] >= base[k] for k in ("fully_hidden", "legacy_hidden")) and all(
        m[k] <= base[k] for k in
        ("extra_values", "extra_nonspace_chars", "changed_clean_docs"))


def selfcheck():
    x = attribution("abcde ", [0, 0, 0, 0, 1, 0], [1]*6,
                    [1, 0, 1, 0, 0, 1], [0, 1, 1, 0, 0, 1])
    assert x == Counter(rules_only=1, model_only=1, both=1, interaction_only=1)
    base = Counter(fully_hidden=5, legacy_hidden=5, extra_values=2)
    assert eligible(base, base)
    assert not eligible(base + Counter(lost_gold_chars=1), base)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("artifact", type=Path)
    args = p.parse_args()
    selftest()
    selfcheck()
    verify_artifact(args.artifact)
    socket.socket.connect = socket.socket.connect_ex = socket.create_connection = blocked
    engine = DirectEngine(args.artifact, threads=2)
    rules = PatternResolver(DEFAULT_PATTERNS + AMOUNT_PATTERNS, strict=True)
    train, origin_train, n = run(engine, "abc", GRID, rules)
    candidates = [c for c in GRID if eligible(train[c], train[BASE])]
    chosen = min(candidates, key=lambda c: (
        -train[c]["fully_hidden"], train[c]["extra_nonspace_chars"],
        train[c]["extra_values"], c))
    print(json.dumps({"development_docs": n, "selected": chosen,
        "origins": dict(origin_train),
        "variants": [{"config": c, "metrics": dict(train[c]),
                      "eligible": c in candidates} for c in GRID]}), flush=True)
    check, origin_check, m = run(engine, "d", list(dict.fromkeys((BASE, chosen))), rules)
    baseline = train[BASE] + check[BASE]
    if n + m != 400 or any(baseline[k] != v for k, v in
            {"total": 661, "fully_hidden": 638, "extra_values": 1064,
             "extra_nonspace_chars": 8876}.items()):
        raise ValueError("CP163 baseline mismatch")
    print(json.dumps({"diagnostic_docs": m, "baseline": dict(check[BASE]),
        "candidate": dict(check[chosen]), "origins": dict(origin_check),
        "combined_origins": dict(origin_train + origin_check),
        "diagnostic_gate": eligible(check[chosen], check[BASE]),
        "independent_holdout": False}), flush=True)


if __name__ == "__main__":
    main()
