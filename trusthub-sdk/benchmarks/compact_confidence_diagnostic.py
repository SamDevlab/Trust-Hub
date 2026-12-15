"""CP217: diagnose overlong spans caused by biased compact BIO decoding.

Frozen compact model, no training, no new attack generation. Development
A-C excludes the previously fixed reference sample; D and the previously
inspected Portuguese corpus are diagnostics only. Never read E.
Only aggregate metrics are written. No deployment or automatic promotion.
"""
import argparse
import json
import re
import socket
import time
from collections import Counter
from pathlib import Path

from defensive_resolver_eval import block
from lab_defensive_metrics import redaction_metrics, _summary
from local_compact_names import REFERENCE, load
from trusthub.vault import PatternResolver, SemanticTokenizer, TokenVault
from trusthub.vault.local_compact_names import (
    CONFIG, LocalCompactNameResolver, consensus, decode, units,
)
from trusthub.vault.resolvers import Finding

POLICIES = ("submitted", "raw-word", "long-span-guard", "long-span-raw-fallback")


class Replay:
    name = "lab-compact-replay"

    def __init__(self, findings):
        self.findings = findings

    def find(self, text):
        return self.findings

    def classify_fields(self, paths):
        return {}


def findings(text, chunks, policy):
    result = set()
    for rows in chunks:
        biased = consensus(text, rows, CONFIG)
        raw = decode(text, rows, ("word", 0, 0, 0))
        word_units = units(rows, "word")
        if policy == "raw-word":
            selected = raw
        else:
            selected = []
            for a, b, kind in biased:
                relevant = [(x, y, e) for x, y, e in word_units if a <= x < y <= b]
                ids = (1, 2) if kind == "PERSON" else (3, 4)
                support = sum(max(e[j] for j in ids) >= e[0] for _, _, e in relevant)
                # Fixed structural guard: an unusually long span with weak raw
                # evidence should be studied separately from ordinary names.
                weak_long = len(relevant) > 8 and 2 * support < len(relevant)
                if policy == "submitted" or not weak_long:
                    selected.append((a, b, kind))
                elif policy == "long-span-raw-fallback":
                    selected.extend((x, y, k) for x, y, k in raw if k == kind and a <= x < y <= b)
        result.update(selected)
    return [Finding(a, b, k, "cp217-compact-diagnostic") for a, b, k in sorted(result)]


def audit(docs, model):
    records = {p: [] for p in POLICIES}
    name_counts = {p: Counter() for p in POLICIES}
    long_counts = Counter()
    losses = Counter()
    clean = Counter()
    rules = PatternResolver(strict=True)
    for doc in docs:
        text = doc["text"]
        t = time.perf_counter()
        with model._lock:
            chunks = model._engine.infer(text)
        inference_ms = (time.perf_counter() - t) * 1000
        original = None
        for policy in POLICIES:
            t = time.perf_counter()
            spans = findings(text, chunks, policy)
            long_counts[policy] += sum(len(text[f.start:f.end].split()) > 8 for f in spans)
            vault = TokenVault()
            output = SemanticTokenizer(vault, [rules, Replay(spans)]).tokenize(text)
            m = redaction_metrics(doc, text, output, vault)
            elapsed = inference_ms + (time.perf_counter() - t) * 1000
            records[policy].append({**m, "elapsed_ms": elapsed})
            clean[policy] += int(not doc["sensitive"] and output != text)
            mask = m["_redaction_mask"]
            if original is None:
                original = mask
            for item, hidden in zip(doc["sensitive"], m["statuses"], strict=True):
                if item["kind"] not in ("PERSON", "ORG"):
                    continue
                pos = [i for match in re.finditer(re.escape(item["value"]), text)
                       for i in range(*match.span()) if not text[i].isspace()]
                name_counts[policy].update(total=1, official=int(hidden),
                    full=int(bool(pos) and all(mask[i] for i in pos)))
                losses[policy] += sum(bool(original[i] and not mask[i]) for i in pos)
    return {p: {**_summary(records[p]), "names": dict(name_counts[p]),
                "lost_name_chars_vs_submitted": losses[p],
                "long_name_spans": long_counts[p], "changed_clean": clean[p]}
            for p in POLICIES}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("artifact", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    docs = load("abcd")
    exclude = {r[0] for r in REFERENCE}
    train = [d for i, d in enumerate(docs[:320]) if i % 100 not in exclude]
    diag = [d for i, d in enumerate(docs[320:], 320) if i % 100 not in exclude]
    pt = json.loads(Path("benchmarks/corpus/set_pt_br.json").read_text(encoding="utf-8"))
    assert len(docs) == 400 and len(train) == 288 and len(diag) == 72
    assert len(pt) == 20 and sum(len(d["sensitive"]) for d in pt) == 60
    socket.socket.connect = socket.socket.connect_ex = socket.create_connection = socket.getaddrinfo = block
    model = LocalCompactNameResolver(a.artifact, threads=2)
    reports = {}
    for scope, subset in (("abc-development", train), ("d-reused-diagnostic", diag),
                          ("pt-br-reused-diagnostic", pt)):
        report = audit(subset, model)
        reports[scope] = report
        for policy, metrics in report.items():
            print(json.dumps({"cp217": True, "scope": scope, "policy": policy, **metrics,
                              "diagnostic_only": True, "automatic_promotion": False}), flush=True)
    a.out.write_text(json.dumps(reports), encoding="utf-8")


if __name__ == "__main__":
    main()
