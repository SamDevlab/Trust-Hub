"""CP168: diagnostic leave-one-rule-out replay, never a production policy.

Measure actual counterfactual redaction, including token merging and repetition,
rather than treating raw span overlap as causal. Only A-D; no raw text logs.
"""
import argparse
import json
import socket
from collections import Counter
from pathlib import Path

from lab_cp162_calibration import FixedResolver, blocked, infer, verify_artifact
from lab_cp164_false_positive_audit import BASE, filtered, evaluate, gold_mask
from lab_cp160_direct_ort import DirectEngine
from trusthub.vault import AMOUNT_PATTERNS, DEFAULT_PATTERNS, PatternResolver

TARGETS = ("any-code", "any-amount", "day-and-month",
           "any-spaced-number", "any-date", "any-spoken-number")
VARIANTS = (None,) + TARGETS


class RuleReplay:
    name = "patterns"

    def __init__(self, findings, omitted=None):
        self.findings = tuple(f for f in findings if f.rule != omitted)

    def find(self, text):
        return self.findings

    def classify_fields(self, paths):
        return {}


def delta(text, gold, original, candidate):
    c = Counter()
    for ch, g, old, new in zip(text, gold, original, candidate, strict=True):
        if ch.isspace() or bool(old) == bool(new):
            continue
        c[("lost" if old else "gained") + ("_gold" if g else "_extra") + "_chars"] += 1
    return c


def selfcheck():
    assert delta("abcd", [1, 1, 0, 0], [1, 0, 1, 0], [0, 1, 0, 1]) == Counter(
        lost_gold_chars=1, gained_gold_chars=1, lost_extra_chars=1, gained_extra_chars=1)
    from trusthub.vault.resolvers import Finding
    findings = [Finding(0, 1, "NUMBER", "any-code"), Finding(1, 2, "DATE", "any-date")]
    assert list(RuleReplay(findings, "any-code").find("ab")) == findings[1:]


def run(engine, rules, sets):
    totals = {key: Counter() for key in VARIANTS}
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
            findings = list(rules.find(text))
            gold = gold_mask(doc)
            base_metrics, base_mask = evaluate(doc, [rules, model])
            for key in VARIANTS:
                metrics, mask = evaluate(doc, [RuleReplay(findings, key), model])
                if key is None and (metrics != base_metrics or mask != base_mask):
                    raise ValueError("Replay changed baseline")
                change = delta(text, gold, base_mask, mask)
                metrics.update(change)
                metrics["documents_losing_gold"] += int(change["lost_gold_chars"] > 0)
                totals[key].update(metrics)
            n += 1
    return n, totals


def report(split, count, totals):
    base = totals[None]
    rows = []
    for key in TARGETS:
        m = totals[key]
        savings = base["extra_nonspace_chars"] - m["extra_nonspace_chars"]
        if savings != m["lost_extra_chars"] - m["gained_extra_chars"]:
            raise ValueError("Counterfactual accounting mismatch")
        rows.append({"omitted_rule": key, "net_extra_chars_removed": savings,
            "metrics": dict(m), "no_annotated_character_loss": m["lost_gold_chars"] == 0})
    print(json.dumps({"split": split, "documents": count, "baseline": dict(base),
                      "diagnostics": rows, "policy_changed": False}), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("artifact", type=Path)
    args = p.parse_args()
    selfcheck()
    verify_artifact(args.artifact)
    socket.socket.connect = socket.socket.connect_ex = socket.create_connection = blocked
    engine = DirectEngine(args.artifact, threads=2)
    rules = PatternResolver(DEFAULT_PATTERNS + AMOUNT_PATTERNS, strict=True)
    n, a = run(engine, rules, "abc")
    m, d = run(engine, rules, "d")
    base = a[None] + d[None]
    if n + m != 400 or any(base[k] != v for k, v in
        {"total": 661, "fully_hidden": 638, "extra_values": 1064,
         "extra_nonspace_chars": 8876}.items()):
        raise ValueError("CP163 baseline mismatch")
    report("abc", n, a)
    report("d", m, d)


if __name__ == "__main__":
    main()
