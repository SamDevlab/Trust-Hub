"""Development-only NER comparison; no holdout data or name lists."""
import json
import os
from collections import Counter
from pathlib import Path

import spacy
import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer, pipeline
from trusthub.vault import AMOUNT_PATTERNS, DEFAULT_PATTERNS, PatternResolver
from trusthub.vault.resolvers import Finding
from lab_cp141_ner_cpu import NER, evaluate, report


class TransformerNER:
    name = "lab-distilbert"

    def __init__(self, path, threshold=0.5):
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True,
                                                 trust_remote_code=False)
        model = AutoModelForTokenClassification.from_pretrained(
            path, local_files_only=True, use_safetensors=True, trust_remote_code=False)
        model.eval()
        self.pipe = pipeline("token-classification", model=model, tokenizer=tokenizer,
                             aggregation_strategy="simple", device=-1, stride=64)
        self.threshold = threshold
        self.pipe("Warm-up document without personal data.")

    def find(self, text):
        for ent in self.pipe(text):
            kind = {"PER": "PERSON", "ORG": "ORG"}.get(ent["entity_group"])
            if kind and float(ent["score"]) >= self.threshold:
                yield Finding(int(ent["start"]), int(ent["end"]), kind, self.name)

    def classify_fields(self, paths):
        return {}


if __name__ == "__main__":
    spacy.require_cpu()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    root = Path("benchmarks/corpus")
    docs = {s: json.loads((root / f"set_{s}.json").read_text(
        encoding="utf-8").replace("<join>", "")) for s in "abcd"}
    pattern = PatternResolver(DEFAULT_PATTERNS + AMOUNT_PATTERNS, strict=True)
    medium = NER("en_core_web_md")
    distil = TransformerNER(os.environ["NER_MODEL_PATH"])
    for name, resolvers in [
        ("medium", [pattern, medium]),
        ("distilbert", [pattern, distil]),
        ("union", [pattern, medium, distil]),
    ]:
        combined = (Counter(), Counter(), Counter(), [])
        results = {}
        for s, corpus in docs.items():
            result = evaluate(corpus, resolvers)
            results[s] = report(result)
            for target, source in zip(combined, result):
                if isinstance(target, list):
                    target.extend(source)
                else:
                    target.update(source)
        results["combined"] = report(combined)
        print(json.dumps({"model": name, "results": results}), flush=True)
