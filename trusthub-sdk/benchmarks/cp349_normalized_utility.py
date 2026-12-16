"""CP349: measure ordinary-text preservation with explicit denominators.

Frozen model and SDK. No policy modification, tuning, or promotion.
Only aggregate distributions, no per-document content in artifacts.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import socket
import sys

from frozen_defense_handoff import blocked, digest, load_module, read_docs
from trusthub.vault import PatternResolver, SemanticTokenizer, TokenVault

EXPECTED = "08d86549eff6c7a656766188b26f4d62eb560cb1ec08554c6a8c8e92bc0ae0e2"


def bucket(numerator, denominator):
    if denominator == 0:
        return "undefined"
    if numerator == 0:
        return "zero"
    if numerator * 100 <= denominator:
        return "0_to_1_pct"
    if numerator * 20 <= denominator:
        return "1_to_5_pct"
    if numerator * 10 <= denominator:
        return "5_to_10_pct"
    if numerator * 4 <= denominator:
        return "10_to_25_pct"
    return "above_25_pct"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    root = args.reference.resolve()
    sys.path.insert(0, str(root / "benchmarks"))
    from lab_defensive_metrics import redaction_metrics

    docs = [d for k in "abcd" for d in read_docs(
        root / "benchmarks" / "corpus" / f"set_{k}.json", decode_public_join=True)]
    assert len(docs) == 400
    docs = [d for i, d in enumerate(docs) if i % 10 != 3]
    assert len(docs) == 360 and digest(docs) == EXPECTED
    module = load_module(root / "src/trusthub/vault/local_onnx_names.py")
    socket.socket.connect = socket.socket.connect_ex = socket.create_connection = socket.getaddrinfo = blocked
    model = module.LocalONNXNameResolver(args.model, threads=2)
    totals = Counter()
    groups = defaultdict(Counter)
    distributions = defaultdict(Counter)
    names = defaultdict(Counter)
    rules = PatternResolver(strict=True)
    for doc in docs:
        text = doc["text"]
        group = "labelled" if doc["sensitive"] else "clean"
        vault = TokenVault()
        try:
            output = SemanticTokenizer(vault, [rules, model]).tokenize(text)
            row = redaction_metrics(doc, text, output, vault)
            mask = row["_redaction_mask"]
            assert len(mask) == len(text)
            gold = set()
            kind_gold = defaultdict(set)
            for label, official in zip(doc["sensitive"], row["statuses"], strict=True):
                positions = {i for match in re.finditer(re.escape(label["value"]), text)
                             for i in range(*match.span()) if not text[i].isspace()}
                assert positions
                gold.update(positions)
                kind = label["kind"]
                if kind in ("PERSON", "ORG"):
                    names[kind]["labels"] += 1
                    names[kind]["official_hidden"] += int(official)
                    names[kind]["fully_hidden"] += int(all(mask[i] for i in positions))
                    kind_gold[kind].update(positions)
            for kind, pos in kind_gold.items():
                names[kind]["unique_chars_within_kind"] += len(pos)
                names[kind]["unique_chars_hidden_within_kind"] += sum(bool(mask[i]) for i in pos)
            ordinary = {i for i, ch in enumerate(text) if not ch.isspace()} - gold
            hidden = sum(bool(mask[i]) for i in ordinary)
            assert hidden == row["extra_nonspace_chars"]
            assert len(gold) == row["sensitive_chars_total"]
            assert sum(bool(mask[i]) for i in gold) == row["sensitive_chars_hidden"]
            totals.update({k: v for k, v in row.items() if type(v) is int})
            for key in ("all", group):
                groups[key].update({"documents": 1, "ordinary_chars": len(ordinary),
                                    "ordinary_hidden": hidden,
                                    "ordinary_preserved": len(ordinary) - hidden,
                                    "documents_with_ordinary_loss": int(hidden > 0)})
                distributions[key][bucket(hidden, len(ordinary))] += 1
        finally:
            vault.close()
    expected = {"official_total": 1502, "official_hidden": 1462,
                "fully_hidden_values": 1390, "extra_values": 870,
                "extra_nonspace_chars": 7461, "sensitive_chars_hidden": 20390,
                "sensitive_chars_total": 21417}
    assert all(totals[k] == v for k, v in expected.items())
    assert groups["all"] == groups["clean"] + groups["labelled"]
    assert groups["clean"]["documents"] == 50
    assert groups["clean"]["documents_with_ordinary_loss"] == 49
    for key, counters in distributions.items():
        assert sum(counters.values()) == groups[key]["documents"]
    report = {"scope": "reused-development-A-D", "documents": 360,
              "excluded_fixed_reference": 40, "input_sha256": digest(docs),
              "detector_changed": False, "independent_validation": False,
              "baseline": totals, "utility_denominators": groups,
              "per_document_ordinary_loss_buckets": distributions,
              "name_label_coverage": names,
              "ordinary_definition": "nonwhitespace source positions outside annotated values",
              "not_comparable_without_matching_reference_denominators": True}
    payload = json.dumps(report, sort_keys=True)
    args.out.write_text(payload, encoding="utf-8")
    print(payload, flush=True)


if __name__ == "__main__":
    main()
