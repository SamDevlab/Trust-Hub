"""Measure INT8 CPU speed and complete name coverage; A-D only, never E."""
import json
import os
import re
import time
from collections import Counter
from pathlib import Path

import spacy
import torch
from trusthub.vault import (
    AMOUNT_PATTERNS, DEFAULT_PATTERNS, PatternResolver, SemanticTokenizer, TokenVault,
)
from trusthub.vault.resolvers import Finding
from trusthub.vault.tokens import TOKEN
from lab_cp141_ner_cpu import NER, report
from lab_cp142_transformer_ner import TransformerNER


def original_mask(original, tokenized, vault):
    """Map the actual redactions back to character offsets in original text."""
    mask = bytearray(len(original))
    source = output = 0
    for match in TOKEN.finditer(tokenized):
        before = tokenized[output:match.start()]
        assert original[source:source + len(before)] == before
        source += len(before)
        value = vault.value_of(match.group())
        if value is None:
            value = match.group()
        else:
            mask[source:source + len(value)] = b"\x01" * len(value)
        assert original[source:source + len(value)] == value
        source += len(value)
        output = match.end()
    assert original[source:] == tokenized[output:]
    assert len(mask) == len(original)
    return mask


def fully_hidden(original, value, mask):
    matches = list(re.finditer(re.escape(value), original)) if value else []
    return bool(matches) and all(
        all(mask[i] or original[i].isspace() for i in range(*m.span()))
        for m in matches
    )


class TestResolver:
    name = "synthetic-coverage-probe"

    def __init__(self, spans):
        self.spans = spans

    def find(self, text):
        return [Finding(a, b, "PERSON", self.name) for a, b in self.spans]

    def classify_fields(self, paths):
        return {}


def verify_metric():
    text = "Amelia Finch called."
    for spans, expected in [([(0, 6)], False), ([(0, 6), (7, 12)], True)]:
        vault = TokenVault()
        clean = SemanticTokenizer(vault, [TestResolver(spans)]).tokenize(text)
        visible = TOKEN.sub(" ", clean)
        assert "Amelia Finch" not in visible
        assert fully_hidden(text, "Amelia Finch", original_mask(text, clean, vault)) == expected
    text = "Amelia Finch met Amelia Finch."
    vault = TokenVault()
    clean = SemanticTokenizer(vault, [TestResolver([(0, 12), (17, 23)])]).tokenize(text)
    assert fully_hidden(text, "Amelia Finch", original_mask(text, clean, vault)) == (
        "Finch" not in TOKEN.sub(" ", clean)
    )
    print(json.dumps({"metric_probes": "passed"}), flush=True)


def measure(docs, resolvers):
    total, found, extras, full = Counter(), Counter(), Counter(), Counter()
    timings = []
    for record in docs:
        text = record["text"]
        vault = TokenVault()
        started = time.perf_counter()
        clean = SemanticTokenizer(vault, resolvers).tokenize(text)
        timings.append((time.perf_counter() - started) * 1000)
        mask = original_mask(text, clean, vault)
        visible = TOKEN.sub(" ", clean)
        labels = [item["value"] for item in record["sensitive"]]
        for item in record["sensitive"]:
            k, value = item["kind"], item["value"]
            total[k] += 1
            found[k] += value not in visible
            if k in ("PERSON", "ORG"):
                full[k] += fully_hidden(text, value, mask)
        for kind, value in vault.known_values():
            if not any(value in label or label in value for label in labels):
                extras[kind] += 1
    metrics = report((total, found, extras, timings))
    metrics["fully_hidden_names"] = sum(full.values())
    metrics["full_name_recall_pct"] = round(100 * sum(full.values()) / metrics["names_total"], 2)
    metrics["full_by_kind"] = dict(full)
    return metrics


if __name__ == "__main__":
    verify_metric()
    spacy.require_cpu()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    root = Path("benchmarks/corpus")
    docs = [r for s in "abcd" for r in json.loads((root / f"set_{s}.json").read_text(
        encoding="utf-8").replace("<join>", ""))]
    rules = PatternResolver(DEFAULT_PATTERNS + AMOUNT_PATTERNS, strict=True)
    medium = NER("en_core_web_md")
    transformer = TransformerNER(os.environ["NER_MODEL_PATH"])
    baseline = measure(docs, [rules, medium, transformer])
    print(json.dumps({"precision": "fp32", "metrics": baseline}), flush=True)
    engines = torch.backends.quantized.supported_engines
    engine = next((e for e in ("x86", "fbgemm", "onednn") if e in engines), None)
    if engine is None:
        raise RuntimeError(f"No suitable CPU quantization engine: {engines}")
    torch.backends.quantized.engine = engine
    model = torch.ao.quantization.quantize_dynamic(
        transformer.pipe.model, {torch.nn.Linear}, dtype=torch.qint8, inplace=False
    )
    count = sum(isinstance(m, torch.ao.nn.quantized.dynamic.Linear) for m in model.modules())
    assert count > 0
    model.eval()
    transformer.pipe.model = model
    probe = "Amelia Finch works at Northwind Robotics in London."
    findings = {(f.kind, f.start, f.end) for f in transformer.find(probe)}
    assert {("PERSON", 0, 12), ("ORG", 22, 40)} <= findings
    print(json.dumps({"quantized_linear_modules": count, "engine": engine}), flush=True)
    metrics = measure(docs, [rules, medium, transformer])
    print(json.dumps({"precision": "int8", "metrics": metrics}), flush=True)
