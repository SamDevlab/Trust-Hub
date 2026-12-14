"""Selective INT8 and complete-word coverage; development sets A-D, never E."""
import gc
import json
import os
import unicodedata
from pathlib import Path

import spacy
import torch
from trusthub.vault import AMOUNT_PATTERNS, DEFAULT_PATTERNS, PatternResolver
from trusthub.vault.resolvers import Finding
from lab_cp141_ner_cpu import NER
from lab_cp142_transformer_ner import TransformerNER
from lab_cp145_int8_coverage import measure, verify_metric


def letter(char):
    return char.isalpha() or unicodedata.category(char).startswith("M")


def expand_word(text, finding):
    """Expand a fragment within a word, not across whitespace or punctuation."""
    start, end = finding.start, finding.end
    if not (0 <= start < end <= len(text)):
        raise ValueError("invalid span")
    if not all(letter(ch) or ch in " '-’" for ch in text[start:end]):
        return finding
    while start > 0 and letter(text[start-1]) and letter(text[start]):
        start -= 1
    while end < len(text) and letter(text[end-1]) and letter(text[end]):
        end += 1
    return Finding(start, end, finding.kind, finding.rule)


class WordResolver:
    name = "lab-complete-word"

    def __init__(self, *resolvers):
        self.resolvers = resolvers

    def find(self, text):
        for resolver in self.resolvers:
            for item in resolver.find(text):
                yield expand_word(text, item)

    def classify_fields(self, paths):
        return {}


def probes():
    for text, a, b, expected in [
        ("Ms. Amelia Finch", 5, 8, (4, 10)),
        ("Northwind Robotics", 0, 5, (0, 9)),
        ("Amelia Finch", 0, 6, (0, 6)),
        ("A12B", 0, 3, (0, 3)),
        ("María", 2, 4, (0, 5)),
    ]:
        result = expand_word(text, Finding(a,b,"PERSON","probe"))
        assert (result.start,result.end) == expected, (text,result,expected)


def run():
    verify_metric()
    probes()
    spacy.require_cpu()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    docs = [r for s in "abcd" for r in json.loads(
        Path(f"benchmarks/corpus/set_{s}.json").read_text(encoding="utf-8").replace("<join>", ""))]
    rules = PatternResolver(DEFAULT_PATTERNS + AMOUNT_PATTERNS, strict=True)
    medium = NER("en_core_web_md")
    engines = torch.backends.quantized.supported_engines
    torch.backends.quantized.engine = next(e for e in ("x86","fbgemm","onednn") if e in engines)

    # Keep the final transformer layers and classifier in FP32.
    # Full quantization degraded recall; investigate partial quantization.
    for layers in (0, 2, 4, 6):
        model = TransformerNER(os.environ["NER_MODEL_PATH"])
        original = model.pipe.model
        if layers:
            names = {
                name: torch.ao.quantization.default_dynamic_qconfig
                for name, module in original.named_modules()
                if isinstance(module, torch.nn.Linear)
                and any(name.startswith(f"distilbert.transformer.layer.{i}.")
                        for i in range(layers))
            }
            assert names
            model.pipe.model = torch.ao.quantization.quantize_dynamic(
                original, qconfig_spec=names, inplace=False)
            model.pipe.model.eval()
        count = sum(isinstance(m, torch.ao.nn.quantized.dynamic.Linear)
                    for m in model.pipe.model.modules())
        assert count == layers * 6, (layers, count)
        del original
        probe = {(f.kind,f.start,f.end) for f in model.find(
            "Amelia Finch works at Northwind Robotics in London.")}
        assert {("PERSON",0,12),("ORG",22,40)} <= probe
        for expand in (False,True):
            resolvers = [rules, WordResolver(medium, model)] if expand else [rules,medium,model]
            metrics = measure(docs,resolvers)
            print(json.dumps({"layers_int8":layers,"linear_int8":count,
                              "expand_words":expand,"metrics":metrics}),flush=True)
        del resolvers, model
        gc.collect()


if __name__ == "__main__":
    run()
