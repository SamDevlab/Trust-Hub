"""Audit actual character coverage, independent of the legacy substring score.

This development-only helper reads A-D, never E. Gold annotations may be incomplete;
the extra-character metric is relative to those annotations, not absolute truth.
"""
from __future__ import annotations

import json
import re
import time
from collections import Counter
from pathlib import Path

from trusthub.vault import (
    AMOUNT_PATTERNS, DEFAULT_PATTERNS, PatternResolver, SemanticTokenizer, TokenVault,
)
from trusthub.vault.tokens import TOKEN
from trusthub.vault.resolvers import Finding


def actual_mask(original, tokenized, vault):
    """Recover exact redaction offsets by consuming the reversible token stream."""
    mask = bytearray(len(original))
    pos = out = 0
    for match in TOKEN.finditer(tokenized):
        literal = tokenized[out:match.start()]
        if original[pos:pos + len(literal)] != literal:
            raise ValueError("Literal segment does not round trip")
        pos += len(literal)
        value = vault.value_of(match.group())
        if value is None:
            value = match.group()
        else:
            mask[pos:pos + len(value)] = b"\x01" * len(value)
        if original[pos:pos + len(value)] != value:
            raise ValueError("Token does not round trip")
        pos += len(value)
        out = match.end()
    if original[pos:] != tokenized[out:] or len(mask) != len(original):
        raise ValueError("Token stream does not round trip")
    return mask


def score_document(document, tokenized, vault):
    text = document["text"]
    actual = actual_mask(text, tokenized, vault)
    gold = bytearray(len(text))
    names = Counter()
    visible = TOKEN.sub(" ", tokenized)
    for item in document["sensitive"]:
        value = item["value"]
        if not value:
            raise ValueError("Empty gold label")
        spans = [m.span() for m in re.finditer(re.escape(value), text)]
        for a, b in spans:
            gold[a:b] = b"\x01" * (b-a)
        if item["kind"] not in ("PERSON", "ORG"):
            continue
        names["total"] += 1
        names["legacy_hidden"] += value not in visible
        if not spans:
            names["unmatched_labels"] += 1
            continue
        covered = [all(actual[i] or text[i].isspace() for i in range(a,b))
                   for a,b in spans]
        names["occurrences"] += len(spans)
        names["fully_hidden_occurrences"] += sum(covered)
        names["fully_hidden"] += all(covered)
    names["redacted_nonspace_chars"] = sum(
        a and not c.isspace() for a,c in zip(actual,text))
    names["extra_nonspace_chars"] = sum(
        a and not g and not c.isspace() for a,g,c in zip(actual,gold,text))
    names["clean_docs"] = int(not document["sensitive"])
    names["changed_clean_docs"] = int(not document["sensitive"] and any(actual))
    return names


class FixedResolver:
    name = "metric-probe"
    def __init__(self, spans):
        self.spans = spans
    def find(self, text):
        return [Finding(a,b,"PERSON",self.name) for a,b in self.spans]
    def classify_fields(self, paths):
        return {}


def probe(text, labels, spans):
    doc = {"text": text, "sensitive": [{"value": v,"kind":"PERSON"} for v in labels]}
    vault = TokenVault()
    output = SemanticTokenizer(vault,[FixedResolver(spans)]).tokenize(text)
    return score_document(doc,output,vault)


def selftest():
    # A single surname can disappear from the substring metric while remaining visible.
    a = probe("Amelia Finch called.", ["Amelia Finch"], [(0,6)])
    assert a["legacy_hidden"] == 1 and a["fully_hidden"] == 0
    b = probe("Amelia Finch called.", ["Amelia Finch"], [(0,6),(7,12)])
    assert b["fully_hidden"] == 1 and b["extra_nonspace_chars"] == 0
    c = probe("Amelia Finch called.", ["Amelia Finch"], [(0,len("Amelia Finch called"))])
    assert c["fully_hidden"] == 1 and c["extra_nonspace_chars"] == 6
    d = probe("Ordinary text.", [], [(0,8)])
    assert d["clean_docs"] == 1 and d["changed_clean_docs"] == 1
    assert d["extra_nonspace_chars"] == 8
    e = probe("No match here.", ["Missing Label"], [])
    assert e["unmatched_labels"] == 1 and e["fully_hidden"] == 0
    f = probe("Amelia Finch met Amelia Finch.", ["Amelia Finch"], [(0,6)])
    # Tokenizer can repeat detected first names. Surnames must still be hidden.
    assert f["occurrences"] == 2 and f["fully_hidden"] == 0
    print(json.dumps({"metric_regression_probes":6,"passed":True}),flush=True)


if __name__ == "__main__":
    selftest()
    rules = PatternResolver(DEFAULT_PATTERNS + AMOUNT_PATTERNS, strict=True)
    totals = Counter()
    for s in "abcd":
        path = Path("benchmarks/corpus") / f"set_{s}.json"
        docs = json.loads(path.read_text(encoding="utf-8").replace("<join>",""))
        stats = Counter()
        start = time.perf_counter()
        for doc in docs:
            vault = TokenVault()
            output = SemanticTokenizer(vault,[rules]).tokenize(doc["text"])
            stats.update(score_document(doc,output,vault))
        totals.update(stats)
        print(json.dumps({"set":s,"documents":len(docs),"metrics":dict(stats),
                          "audit_ms":round((time.perf_counter()-start)*1000,2)}),flush=True)
    print(json.dumps({"combined":dict(totals)}),flush=True)
