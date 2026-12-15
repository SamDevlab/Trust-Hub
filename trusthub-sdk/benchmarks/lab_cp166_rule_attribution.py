"""CP166: attribute extra character coverage to rule IDs, without changing policy.

A-C and D are reported separately. Raw span overlap is not causal attribution:
the tokenizer may merge or repeat values. No raw document or value is emitted.
"""
import argparse
import json
import socket
from collections import Counter, defaultdict
from pathlib import Path

from lab_cp162_calibration import FixedResolver, blocked, infer, verify_artifact
from lab_cp164_false_positive_audit import BASE, filtered, evaluate, gold_mask
from lab_cp160_direct_ort import DirectEngine
from trusthub.vault import AMOUNT_PATTERNS, DEFAULT_PATTERNS, PatternResolver


def attribute(text, gold, combined, rules_only, model_only, findings):
    owners = defaultdict(set)
    for f in findings:
        if not 0 <= f.start < f.end <= len(text):
            raise ValueError("Invalid rule span")
        for i in range(f.start, f.end):
            owners[i].add((f.kind, f.rule))
    stats = defaultdict(Counter)
    partition = Counter()
    for i, ch in enumerate(text):
        if ch.isspace() or not combined[i] or not rules_only[i] or model_only[i]:
            continue
        if gold[i]:
            key = "annotated"
        else:
            key = "extra"
            partition["exclusive" if len(owners[i]) == 1 else
                      "overlap" if owners[i] else "unmapped"] += 1
        for owner in owners[i]:
            stats[owner][key + "_raw_overlap"] += 1
            if len(owners[i]) == 1:
                stats[owner][key + "_single_owner"] += 1
    return stats, partition


def selfcheck():
    from trusthub.vault.resolvers import Finding
    stats, p = attribute("abcd", [0, 0, 0, 1], [1]*4, [1]*4, [0]*4,
                         [Finding(0, 2, "PERSON", "a"), Finding(1, 2, "ORG", "b")])
    assert p == Counter(exclusive=1, overlap=1, unmapped=1)
    assert stats[("PERSON", "a")]["extra_raw_overlap"] == 2
    assert stats[("PERSON", "a")]["extra_single_owner"] == 1


def run(engine, rules, sets):
    totals = Counter()
    stats = defaultdict(Counter)
    partition = Counter()
    n = 0
    for s in sets:
        docs = json.loads(Path(f"benchmarks/corpus/set_{s}.json").read_text(
            encoding="utf-8").replace("<join>", ""))
        for doc in docs:
            text = doc["text"]
            spans = set()
            for offset, matches, scores in infer(engine, text):
                spans.update(filtered(offset, matches, scores, BASE))
            model = FixedResolver(spans)
            metrics, combined = evaluate(doc, [rules, model])
            _, rule_mask = evaluate(doc, [rules])
            _, model_mask = evaluate(doc, [model])
            gold = gold_mask(doc)
            per_rule, p = attribute(text, gold, combined, rule_mask, model_mask,
                                    list(rules.find(text)))
            partition.update(p)
            for owner, counts in per_rule.items():
                stats[owner].update(counts)
            totals.update(metrics)
            n += 1
    return n, totals, stats, partition


def report(name, result):
    n, totals, stats, partition = result
    rows = [{"kind": k, "rule": r, **dict(v)} for (k, r), v in stats.items()]
    rows.sort(key=lambda x: (-x.get("extra_single_owner", 0),
                             -x.get("extra_raw_overlap", 0), x["rule"], x["kind"]))
    print(json.dumps({"split": name, "documents": n, "metrics": dict(totals),
        "rules_only_partition": dict(partition), "rule_overlap": rows,
        "policy_changed": False, "causal_attribution": False}), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("artifact", type=Path)
    args = p.parse_args()
    selfcheck()
    verify_artifact(args.artifact)
    socket.socket.connect = socket.socket.connect_ex = socket.create_connection = blocked
    engine = DirectEngine(args.artifact, threads=2)
    rules = PatternResolver(DEFAULT_PATTERNS + AMOUNT_PATTERNS, strict=True)
    a = run(engine, rules, "abc")
    d = run(engine, rules, "d")
    base = a[1] + d[1]
    if a[0] + d[0] != 400 or any(base[k] != v for k, v in
            {"fully_hidden": 638, "total": 661, "extra_values": 1064,
             "extra_nonspace_chars": 8876}.items()):
        raise ValueError("CP163 baseline mismatch")
    if sum(a[3].values()) != 4962 or sum(d[3].values()) != 1407:
        raise ValueError("CP164 attribution mismatch")
    report("abc", a)
    report("d", d)


if __name__ == "__main__":
    main()
