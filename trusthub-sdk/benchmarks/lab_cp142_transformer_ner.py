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
        # The pinned weight revision predates the upstream B/I/O config fix:
        # https://huggingface.co/dslim/distilbert-NER/commit/9fb26d15f1bed09a085123d793eb2480f16b09cd
        labels = ["O", "B-PER", "I-PER", "B-ORG", "I-ORG",
                  "B-LOC", "I-LOC", "B-MISC", "I-MISC"]
        expected = dict(enumerate(labels))
        generic = {i: f"LABEL_{i}" for i in range(len(labels))}
        if model.config.id2label == generic:
            model.config.id2label = expected
            model.config.label2id = {label: i for i, label in expected.items()}
        elif model.config.id2label != expected:
            raise RuntimeError("Unexpected label mapping; refusing to guess")
        model.eval()
        self.pipe = pipeline("token-classification", model=model, tokenizer=tokenizer,
                             aggregation_strategy="simple", device=-1, stride=64)
        self.threshold = threshold
        probe = "Amelia Finch works at Northwind Robotics in London."
        prediction = self.pipe(probe)
        print(json.dumps({"diagnostic": "model_labels",
                          "id2label": model.config.id2label,
                          "probe_outputs": [
                              {"group": str(item["entity_group"]),
                               "start": int(item["start"]),
                               "end": int(item["end"]),
                               "score": float(item["score"])}
                              for item in prediction]}), flush=True)
        actual = {(item.kind, item.start, item.end) for item in self.spans(prediction)}
        if not {("PERSON", 0, 12), ("ORG", 22, 40)} <= actual:
            raise RuntimeError("NER probe did not recover complete person and organization spans")

    def spans(self, prediction):
        merged = []
        for ent in sorted(prediction, key=lambda e: (e["start"], e["end"])):
            kind = {"PER": "PERSON", "PERSON": "PERSON", "ORG": "ORG",
                    "ORGANIZATION": "ORG"}.get(str(ent["entity_group"]).upper())
            if not kind or float(ent["score"]) < self.threshold:
                continue
            start, end = int(ent["start"]), int(ent["end"])
            # A model may split one word into adjacent BIO chunks.
            # Join touching or overlapping same-kind spans, never bridge a gap.
            if merged and merged[-1].kind == kind and start <= merged[-1].end:
                previous = merged.pop()
                merged.append(Finding(previous.start, max(previous.end, end), kind, self.name))
            else:
                merged.append(Finding(start, end, kind, self.name))
        return merged

    def find(self, text):
        yield from self.spans(self.pipe(text))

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
