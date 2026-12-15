"""Reproduce the official score and full-coverage audit on local synthetic data.

By default evaluate only development sets A-D. The maintainers may supply
their own labelled JSON corpus via --corpus. Never tune on the final corpus.
"""
from __future__ import annotations

import argparse
import json
import platform
import re
import statistics
import time
from collections import Counter
from pathlib import Path

from sensitive_values import measure
from trusthub.vault import (
    AMOUNT_PATTERNS,
    DEFAULT_PATTERNS,
    PatternResolver,
    SemanticTokenizer,
    TokenVault,
)
from trusthub.vault.local_onnx_names import LocalONNXNameResolver
from trusthub.vault.tokens import TOKEN


def coverage(document, output, vault):
    text = document["text"]
    mask = bytearray(len(text))
    pos = out = 0
    for match in TOKEN.finditer(output):
        literal = output[out:match.start()]
        if text[pos:pos+len(literal)] != literal:
            raise ValueError("Round-trip mismatch")
        pos += len(literal)
        value = vault.value_of(match.group())
        if value is None:
            value = match.group()
        else:
            mask[pos:pos+len(value)] = bytes([1])*len(value)
        if text[pos:pos+len(value)] != value:
            raise ValueError("Round-trip mismatch")
        pos += len(value)
        out = match.end()
    if text[pos:] != output[out:] or len(mask) != len(text):
        raise ValueError("Round-trip mismatch")
    counts = Counter()
    gold = bytearray(len(text))
    for item in document["sensitive"]:
        value = item["value"]
        if not value:
            raise ValueError("Empty annotation")
        positions = [m.span() for m in re.finditer(re.escape(value), text)]
        for a,b in positions:
            gold[a:b] = bytes([1])*(b-a)
        if item["kind"] in ("PERSON", "ORG"):
            counts["names_total"] += 1
            counts["names_fully_hidden"] += int(bool(positions) and all(
                mask[j] or text[j].isspace() for a,b in positions for j in range(a,b)))
    counts["extra_nonspace_chars"] = sum(bool(m and not g and not c.isspace())
                                         for m,g,c in zip(mask,gold,text))
    return counts


def main():
    p = argparse.ArgumentParser()
    p.add_argument("artifact", type=Path)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--corpus", type=Path)
    args = p.parse_args()
    paths = [args.corpus] if args.corpus else [
        Path(f"benchmarks/corpus/set_{s}.json") for s in "abcd"]
    docs = [d for path in paths for d in json.loads(
        path.read_text(encoding="utf-8").replace("<join>", ""))]
    if not docs:
        raise ValueError("Empty corpus")
    resolver = LocalONNXNameResolver(args.artifact, threads=args.threads)
    rules = PatternResolver(DEFAULT_PATTERNS + AMOUNT_PATTERNS, strict=True)
    resolver.find("A routine administrative message.")
    official = measure(docs, [rules, resolver])
    if official["stopped_by_an_error"]:
        raise ValueError("Official evaluator refused a document")
    times = []
    totals = Counter()
    for doc in docs:
        vault = TokenVault()
        start = time.perf_counter()
        output = SemanticTokenizer(vault, [rules, resolver]).tokenize(doc["text"])
        times.append((time.perf_counter()-start)*1000)
        totals.update(coverage(doc,output,vault))
    if not totals["names_total"]:
        raise ValueError("No names in evaluation corpus")
    print(json.dumps({"official_score":official,"full_coverage":dict(totals),
        "mean_ms":statistics.mean(times),"p95_ms":statistics.quantiles(times,n=100)[94] if len(times)>1 else times[0],
        "fully_hidden_name_percent":100*totals["names_fully_hidden"]/totals["names_total"],
        "machine":platform.machine(),"threads":args.threads,
        "development_only":args.corpus is None}),flush=True)


if __name__ == "__main__":
    main()
