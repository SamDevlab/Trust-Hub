"""CP348: numeric character overlap by initial rule, frozen detector unchanged."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import socket
import sys

from frozen_defense_handoff import blocked, digest, load_module, read_docs
from trusthub.vault import PatternResolver, SemanticTokenizer, TokenVault
from trusthub.vault.tokens import TOKEN
from trusthub.vault.tokenizer import _UNSEEN

EXPECTED = "08d86549eff6c7a656766188b26f4d62eb560cb1ec08554c6a8c8e92bc0ae0e2"


class RecordingResolver:
    def __init__(self, delegate):
        self.delegate = delegate
        self.name = delegate.name
        self.findings = None

    def find(self, text):
        if self.findings is not None:
            raise ValueError("Unexpected repeated invocation")
        self.findings = tuple(self.delegate.find(text))
        return self.findings

    def classify_fields(self, paths):
        return self.delegate.classify_fields(paths)


def coverage(text, findings):
    mask = bytearray(len(text))
    for f in findings:
        if not 0 <= f.start < f.end <= len(text):
            raise ValueError("Invalid finding")
        mask[f.start:f.end] = b"\1" * (f.end - f.start)
    return mask


def spans(text, output, vault):
    src = dst = 0
    for match in TOKEN.finditer(output):
        literal = output[dst:match.start()]
        if not text.startswith(literal, src):
            raise ValueError("Literal roundtrip mismatch")
        src += len(literal)
        value = vault.value_of(match.group())
        actual = match.group() if value is None else value
        if not text.startswith(actual, src):
            raise ValueError("Token roundtrip mismatch")
        end = src + len(actual)
        if value is not None:
            yield src, end, match.group(1), value
        src, dst = end, match.end()
    if text[src:] != output[dst:]:
        raise ValueError("Suffix roundtrip mismatch")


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
    rules = PatternResolver(strict=True)
    totals = Counter()
    kinds = defaultdict(Counter)
    extras = Counter()
    numeric_rule_overlap = defaultdict(Counter)
    numeric_rule_combinations = defaultdict(Counter)
    for doc in docs:
        text = doc["text"]
        if _UNSEEN.sub("", text) != text:
            raise ValueError("Unexpected normalization")
        gold = bytearray(len(text))
        labels = [s["value"] for s in doc["sensitive"]]
        for value in labels:
            for m in re.finditer(re.escape(value), text):
                gold[m.start():m.end()] = b"\1" * len(value)
        pr, mr = RecordingResolver(rules), RecordingResolver(model)
        vault = TokenVault()
        try:
            output = SemanticTokenizer(vault, [pr, mr]).tokenize(text)
            row = redaction_metrics(doc, text, output, vault)
            totals.update({k: v for k, v in row.items() if type(v) is int})
            totals["changed_clean"] += int(not labels and any(row["_redaction_mask"]))
            pm, mm = coverage(text, pr.findings), coverage(text, mr.findings)
            reconstructed = bytearray(len(text))
            initial_rules = defaultdict(set)
            for finding in pr.findings:
                for i in range(finding.start, finding.end):
                    initial_rules[i].add(finding.rule)
            for start, end, kind, value in spans(text, output, vault):
                reconstructed[start:end] = b"\1" * (end - start)
                for i in range(start, end):
                    if text[i].isspace():
                        continue
                    source = ("both" if pm[i] and mm[i] else "rules_only" if pm[i]
                              else "model_only" if mm[i] else "outside_initial_findings")
                    kinds[kind][("sensitive_" if gold[i] else "ordinary_") + source] += 1
                    if kind == "NUMBER":
                        label = "sensitive" if gold[i] else "ordinary"
                        active = sorted(initial_rules[i])
                        numeric_rule_combinations[" + ".join(active) or "no_initial_rule"][label] += 1
                        for rule in active:
                            numeric_rule_overlap[rule][label + "_any"] += 1
                            if len(active) == 1:
                                numeric_rule_overlap[rule][label + "_exclusive"] += 1
            assert bytes(reconstructed) == row["_redaction_mask"]
            for kind, value in vault.known_values():
                if not any(value in label or label in value for label in labels):
                    extras[kind] += 1
        finally:
            vault.close()
    assert totals["official_total"] == 1502
    assert totals["official_hidden"] == 1462
    assert totals["fully_hidden_values"] == 1390
    assert totals["extra_values"] == 870 and sum(extras.values()) == 870
    assert totals["extra_nonspace_chars"] == 7461
    assert totals["changed_clean"] == 49
    assert sum(v for c in kinds.values() for k, v in c.items()
               if k.startswith("ordinary_")) == totals["extra_nonspace_chars"]
    assert sum(v for c in kinds.values() for k, v in c.items()
               if k.startswith("sensitive_")) == totals["sensitive_chars_hidden"]
    for label, expected in (("ordinary", 3897), ("sensitive", 1978)):
        assert sum(c[label] for c in numeric_rule_combinations.values()) == expected
        assert sum(c[label + "_exclusive"] for c in numeric_rule_overlap.values()) == sum(
            c[label] for key, c in numeric_rule_combinations.items()
            if " + " not in key and key != "no_initial_rule")
    report = {"numeric_rule_overlap": numeric_rule_overlap,
              "numeric_rule_combinations": numeric_rule_combinations,
              "documents": len(docs), "excluded_fixed_reference": 40,
              "input_sha256": digest(docs), "detector_changed": False,
              "independent_validation": False, "baseline": totals,
              "extra_values_by_kind": extras,
              "character_source_overlap_by_final_kind": kinds,
              "source_overlap_is_not_counterfactual_causality": True}
    payload = json.dumps(report, sort_keys=True)
    args.out.write_text(payload, encoding="utf-8")
    print(payload, flush=True)


if __name__ == "__main__":
    main()
