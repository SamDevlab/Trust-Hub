"""CP224: experiment with exact e-mail precedence during overlap resolution.

A diagnostic only: the production tokenizer is unchanged. No model tuning,
new attacks, or set E access. Report aggregate results on reused data.
"""
import argparse
import json
import socket
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from trusthub.vault import PatternResolver, SemanticTokenizer, TokenVault
from trusthub.vault import tokenizer
from trusthub.vault.resolvers import Finding, GENERIC_KINDS
from lab_defensive_metrics import redaction_metrics
from local_compact_names import load

BASELINE = tokenizer._without_overlaps


def email_first(text, findings, taken):
    """Experimental exact-identifier precedence; retain EMAIL edge punctuation."""
    covered = bytearray(len(text))
    for start, end in taken:
        covered[start:end] = b"\1" * (end - start)
    kept = []
    for f in sorted(findings, key=lambda f: (
        f.kind != "EMAIL", f.kind in GENERIC_KINDS, f.start - f.end, f.start
    )):
        start = covered.find(0, f.start, f.end)
        while start != -1:
            end = covered.find(1, start, f.end)
            end = f.end if end == -1 else end
            covered[start:end] = b"\1" * (end - start)
            if f.kind != "EMAIL" and (start, end) != (f.start, f.end):
                while start < end and not text[start].isalnum():
                    start += 1
                while end > start and not text[end - 1].isalnum():
                    end -= 1
            if start < end:
                kept.append(Finding(start, end, f.kind, f.rule))
            start = covered.find(0, max(end, start), f.end)
    return sorted(kept, key=lambda f: f.start)


class Replay:
    name = "lab-cp224"

    def __init__(self, findings):
        self.findings = findings

    def find(self, text):
        return self.findings

    def classify_fields(self, paths):
        return {}


def mask(text, spans):
    covered = bytearray(len(text))
    last = 0
    for f in spans:
        assert last <= f.start < f.end <= len(text)
        covered[f.start:f.end] = b"\1" * (f.end - f.start)
        last = f.end
    return covered


def self_test():
    text = "Routine administrative notice for a.b@example.org"
    value = "a.b@example.org"
    start = text.index(value)
    email = Finding(start, len(text), "EMAIL", "synthetic")
    broad = Finding(0, start + 1, "PERSON", "synthetic")
    findings = [email, broad]
    old = mask(text, BASELINE(text, findings, []))
    new = mask(text, email_first(text, findings, []))
    assert not old[start + 1], "Expected baseline punctuation loss"
    assert all(new[start:]), "Email must remain complete"
    assert all(not a or b or c.isspace() for a, b, c in zip(old, new, text, strict=True))
    assert email_first(text, [broad], []) == BASELINE(text, [broad], [])
    assert email_first(text, [email], []) == [email]
    assert email_first(text, findings, [(start, start + 1)])[0].end <= start
    # A known token span must not be overwritten.
    assert not mask(text, email_first(text, findings, [(start, start + 1)]))[start]
    # Existing tokenization must round-trip, and the complete label must be hidden.
    doc = {"text": text, "sensitive": [{"value": value, "kind": "EMAIL"}]}
    r = evaluate_doc(doc, findings, email_first)
    assert r["fully_hidden_values"] == 1
    print("CP224 overlap regression probes passed", flush=True)


def evaluate_doc(doc, findings, fn):
    vault = TokenVault()
    with patch.object(tokenizer, "_without_overlaps", fn):
        output = SemanticTokenizer(vault, [Replay(findings)]).tokenize(doc["text"])
    return redaction_metrics(doc, doc["text"], output, vault)


def audit(docs, model):
    strict = PatternResolver(strict=True)
    totals = {"baseline": Counter(), "candidate": Counter()}
    changed = Counter()
    for doc in docs:
        text = doc["text"]
        findings = list(strict.find(text)) + list(model.find(text))
        old = evaluate_doc(doc, findings, BASELINE)
        new = evaluate_doc(doc, findings, email_first)
        for label, row in (("baseline", old), ("candidate", new)):
            totals[label].update({k: v for k, v in row.items()
                                  if not k.startswith("_") and isinstance(v, int)})
        a, b = old["_redaction_mask"], new["_redaction_mask"]
        changed["documents"] += int(a != b)
        changed["lost_mask_chars"] += sum(bool(x and not y and not c.isspace())
                                        for x, y, c in zip(a, b, text, strict=True))
        changed["gained_mask_chars"] += sum(bool(y and not x and not c.isspace())
                                          for x, y, c in zip(a, b, text, strict=True))
        for item in doc["sensitive"]:
            if item["kind"] != "EMAIL":
                continue
            import re
            positions = [i for m in re.finditer(re.escape(item["value"]), text)
                         for i in range(*m.span()) if not text[i].isspace()]
            changed["email_total"] += 1
            changed["email_baseline_full"] += int(bool(positions) and all(a[i] for i in positions))
            changed["email_candidate_full"] += int(bool(positions) and all(b[i] for i in positions))
    return {"documents": len(docs), "totals": totals, "changes": changed}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--artifact", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    self_test()
    from defensive_resolver_eval import block
    from trusthub.vault.local_compact_names import LocalCompactNameResolver
    docs = load("abcd")
    pt = json.loads(Path("benchmarks/corpus/set_pt_br.json").read_text(encoding="utf-8"))
    assert len(docs) == 400 and len(pt) == 20
    socket.socket.connect = socket.socket.connect_ex = socket.create_connection = socket.getaddrinfo = block
    model = LocalCompactNameResolver(a.artifact, threads=2)
    report = {"cp224": True, "diagnostic_only": True, "automatic_promotion": False,
              "abcd": audit(docs, model), "pt_br": audit(pt, model)}
    payload = json.dumps(report, sort_keys=True)
    print(payload, flush=True)
    a.out.write_text(payload, encoding="utf-8")


if __name__ == "__main__":
    main()
