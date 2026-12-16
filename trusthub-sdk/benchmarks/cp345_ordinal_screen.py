"""CP345: one predeclared ordinal refinement; no production changes.

Development A-D only, disjoint from the frozen 40. Compare the actual SDK
tokenizer, with existing defensive wrappers and exact per-label/character
non-regression. Aggregate output only; no automatic promotion.
"""
import argparse
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
import re
import socket
import sys

from frozen_defense_handoff import blocked, digest, load_module, prepare_wrappers, read_docs
from trusthub.vault import PatternResolver, SemanticTokenizer, TokenVault

ORDINALS = (
    "fourth|fifth|sixth|seventh|eighth|ninth|tenth|eleventh|twelfth|"
    "thirteenth|fourteenth|fifteenth|sixteenth|seventeenth|eighteenth|"
    "nineteenth|twentieth|thirtieth|fortieth|fiftieth|sixtieth|"
    "seventieth|eightieth|ninetieth|hundredth|thousandth|millionth|billionth"
)
OLD = "[a-z]{3,7}th"
NEW = rf"(?=(?:{ORDINALS})\b){OLD}"
RULE = "any-spoken-number"
EXPECTED_DIGEST = "08d86549eff6c7a656766188b26f4d62eb560cb1ec08554c6a8c8e92bc0ae0e2"


class OrdinalResolver(PatternResolver):
    """Lab-only narrow replacement of the arbitrary ordinal-word alternative."""

    def __init__(self):
        super().__init__(strict=True)
        original = self._patterns
        matching = [p for p in original if p.rule == RULE]
        if len(matching) != 1 or matching[0].regex.pattern.count(OLD) != 1:
            raise RuntimeError("Unexpected frozen rule")
        target = matching[0]
        refined = replace(target, regex=re.compile(
            target.regex.pattern.replace(OLD, NEW), target.regex.flags))
        self._patterns = tuple(refined if p is target else p for p in original)


class FixedFindings:
    """Reuse model findings for a single input in both paired runs."""
    name = "paired-model"

    def __init__(self, source, model):
        self.source = source
        self.findings = tuple(model.find(source))

    def find(self, text):
        if text != self.source:
            raise ValueError("Unexpected model input")
        return self.findings

    def classify_fields(self, paths):
        return {}


def self_check():
    base = PatternResolver(strict=True)
    candidate = OrdinalResolver()
    assert len(base._patterns) == len(candidate._patterns)
    assert [a.rule for a, b in zip(base._patterns, candidate._patterns, strict=True)
            if a != b] == [RULE]
    for text, expected in [("one growth two", False), ("one fourth two", True),
                           ("one sixth two", True), ("one two three", True)]:
        assert any(f.rule == RULE for f in base.find(text))
        assert any(f.rule == RULE for f in candidate.find(text)) == expected


def evaluate(doc, text, rules, model, metrics):
    vault = TokenVault()
    try:
        result = SemanticTokenizer(vault, [rules, model]).tokenize(text)
        return metrics(doc, text, result, vault)
    finally:
        vault.close()


def label_positions(doc, text):
    return [set(i for m in re.finditer(re.escape(label["value"]), text)
                for i in range(*m.span()) if not text[i].isspace())
            for label in doc["sensitive"]]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    self_check()
    root = args.reference.resolve()
    sys.path.insert(0, str(root / "benchmarks"))
    from lab_defensive_metrics import redaction_metrics
    from fool_the_detector import ATTACKS
    from trusthub.vault.tokenizer import _UNSEEN

    docs = [d for k in "abcd" for d in read_docs(
        root / "benchmarks" / "corpus" / f"set_{k}.json", decode_public_join=True)]
    assert len(docs) == 400
    docs = [d for i, d in enumerate(docs) if i % 10 != 3]
    assert len(docs) == 360 and digest(docs) == EXPECTED_DIGEST
    wrappers = prepare_wrappers(ATTACKS)
    module = load_module(root / "src/trusthub/vault/local_onnx_names.py")
    socket.socket.connect = socket.socket.connect_ex = socket.create_connection = socket.getaddrinfo = blocked
    model = module.LocalONNXNameResolver(args.model, threads=2)
    base, candidate = PatternResolver(strict=True), OrdinalResolver()
    rows = {part: {k: {policy: Counter() for policy in ("base", "candidate")}
                   for k in wrappers} for part in ("even", "odd")}
    losses = {part: {k: Counter() for k in wrappers} for part in rows}
    for i, doc in enumerate(docs):
        part = "even" if i % 2 == 0 else "odd"
        source = doc["text"]
        normal = {}
        for key, wrapper in wrappers.items():
            left, right = (piece.format() for piece in wrapper.split("{text}"))
            text = left + source + right
            offset = len(left)
            cache = FixedFindings(_UNSEEN.sub("", text), model)
            gold = label_positions(doc, text)
            source_gold = label_positions(doc, source)
            gold_union = set().union(*gold)
            pair = {}
            for policy, resolver in (("base", base), ("candidate", candidate)):
                row = evaluate(doc, text, resolver, cache, redaction_metrics)
                total = rows[part][key][policy]
                total.update({k: v for k, v in row.items() if type(v) is int})
                mask = row["_redaction_mask"]
                srcmask = mask[offset:offset + len(source)]
                full = tuple(all(srcmask[j] for j in pos) for pos in source_gold)
                total["changed_clean_source"] += int(not source_gold and any(srcmask))
                if key == "none":
                    normal[policy] = (row["statuses"], full)
                else:
                    orig, orig_full = normal[policy]
                    total["normal_hidden"] += sum(orig)
                    total["retained"] += sum(a and b for a, b in zip(orig, row["statuses"], strict=True))
                    total["normal_full"] += sum(orig_full)
                    total["retained_full"] += sum(a and b for a, b in zip(orig_full, full, strict=True))
                pair[policy] = (row, mask, full)
            b, bm, bf = pair["base"]
            c, cm, cf = pair["candidate"]
            loss = losses[part][key]
            loss["official_labels"] += sum(a and not z for a, z in zip(b["statuses"], c["statuses"], strict=True))
            loss["full_labels"] += sum(a and not z for a, z in zip(bf, cf, strict=True))
            loss["sensitive_chars"] += sum(bool(bm[j] and not cm[j]) for j in gold_union)
            loss["clean_source_regressions"] += int(not source_gold and not any(bm[offset:offset+len(source)])
                                                  and any(cm[offset:offset+len(source)]))
            loss["docs"] += 1
    # Baseline normal counts must match CP343 exactly before interpreting changes.
    expected = {"official_hidden": 1462, "fully_hidden_values": 1390,
                "extra_values": 870, "extra_nonspace_chars": 7461,
                "official_total": 1502}
    actual = sum((rows[part]["none"]["base"] for part in rows), Counter())
    if any(actual[k] != v for k, v in expected.items()):
        raise RuntimeError("CP343 baseline mismatch")
    gates = {}
    for part, cases in rows.items():
        gates[part] = {}
        for key, policies in cases.items():
            b, c = policies["base"], policies["candidate"]
            loss = losses[part][key]
            retention = all(
                (not b[den] or (bool(c[den]) and c[num]*b[den] >= b[num]*c[den]))
                for num, den in (("retained", "normal_hidden"), ("retained_full", "normal_full")))
            gates[part][key] = (
                all(loss[k] == 0 for k in ("official_labels", "full_labels",
                    "sensitive_chars", "clean_source_regressions"))
                and retention
                and c["extra_values"] <= b["extra_values"]
                and c["extra_nonspace_chars"] <= b["extra_nonspace_chars"]
                and c["changed_clean_source"] <= b["changed_clean_source"]
                and (key != "none" or (c["extra_values"] < b["extra_values"]
                    and c["extra_nonspace_chars"] < b["extra_nonspace_chars"]))
            )
    # Only a development screen. Even a pass is not permission to promote.
    report = {"scope": "reused-development-A-D", "documents": len(docs),
              "excluded_fixed_reference": 40, "input_sha256": digest(docs),
              "independent_validation": False, "automatic_promotion": False,
              "candidate": "lexically constrained ordinal alternative",
              "rows": rows, "paired_losses": losses, "gates": gates,
              "development_gate_pass": all(v for part in gates.values() for v in part.values())}
    payload = json.dumps(report, sort_keys=True)
    args.out.write_text(payload, encoding="utf-8")
    print(payload, flush=True)


if __name__ == "__main__":
    main()
