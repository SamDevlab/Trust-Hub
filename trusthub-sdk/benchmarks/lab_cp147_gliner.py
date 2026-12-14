"""Alternative span-based NER benchmark; synthetic A-D only, never set E."""
from __future__ import annotations

import json
import os
import re
import statistics
import time
from collections import Counter
from pathlib import Path

import torch
from gliner import GLiNER
from trusthub.vault import (
    AMOUNT_PATTERNS, DEFAULT_PATTERNS, PatternResolver, SemanticTokenizer, TokenVault,
)
from trusthub.vault.resolvers import Finding
from lab_cp147_metric_audit import score_document, selftest


def chunks(text, size=96, overlap=16):
    """Cover long documents with overlapping word windows and original offsets."""
    words = list(re.finditer(r"\S+", text))
    if len(words) <= size:
        yield 0, text
        return
    for first in range(0, len(words), size-overlap):
        last = min(first+size,len(words))
        start = words[first].start()
        end = words[last-1].end()
        yield start, text[start:end]
        if last == len(words):
            break


class SpanNER:
    name = "lab-gliner"

    def __init__(self, model, threshold):
        self.model = model
        self.threshold = threshold

    def find(self, text):
        candidates = set()
        for offset, segment in chunks(text):
            for ent in self.model.predict_entities(
                segment, ["person", "organization"], threshold=self.threshold
            ):
                kind = {"person":"PERSON", "organization":"ORG"}.get(ent["label"])
                a,b = int(ent["start"]),int(ent["end"])
                if kind is None or not 0 <= a < b <= len(segment):
                    raise ValueError("Unexpected entity label or offsets")
                if segment[a:b] != ent["text"]:
                    raise ValueError("Unexpected entity text")
                candidates.add((offset+a,offset+b,kind))
        for a,b,kind in sorted(candidates):
            yield Finding(a,b,kind,self.name)

    def classify_fields(self, paths):
        return {}


def evaluate(docs, resolver):
    rules = PatternResolver(DEFAULT_PATTERNS + AMOUNT_PATTERNS, strict=True)
    totals = Counter()
    extra_values = 0
    timings = []
    for doc in docs:
        vault = TokenVault()
        t = time.perf_counter()
        output = SemanticTokenizer(vault,[rules,resolver]).tokenize(doc["text"])
        timings.append((time.perf_counter()-t)*1000)
        totals.update(score_document(doc,output,vault))
        labels = [item["value"] for item in doc["sensitive"]]
        extra_values += sum(not any(v in label or label in v for label in labels)
                            for _,v in vault.known_values())
    return {"documents":len(docs), **dict(totals), "extra_values":extra_values,
            "legacy_recall_pct":round(100*totals["legacy_hidden"]/totals["total"],2),
            "full_recall_pct":round(100*totals["fully_hidden"]/totals["total"],2),
            "mean_ms":round(statistics.mean(timings),3),
            "p95_ms":round(statistics.quantiles(timings,n=100)[94],3)}


if __name__ == "__main__":
    selftest()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    model_path = Path(os.environ["GLINER_MODEL_PATH"])
    assert (model_path/"model.safetensors").is_file()
    assert not (model_path/"pytorch_model.bin").exists()
    model = GLiNER.from_pretrained(str(model_path), map_location="cpu",load_tokenizer=True)
    model.float()
    model.eval()
    assert all(p.device.type == "cpu" for p in model.parameters())
    resolver = SpanNER(model,0.4)
    probe = "Amelia Finch works at Northwind Robotics in London."
    output = list(resolver.find(probe))
    print(json.dumps({"synthetic_probe":[[f.kind,f.start,f.end] for f in output]}),flush=True)
    assert {("PERSON",0,12),("ORG",22,40)} <= {(f.kind,f.start,f.end) for f in output}
    sets = {s:json.loads(Path(f"benchmarks/corpus/set_{s}.json").read_text(
        encoding="utf-8").replace("<join>","")) for s in "abcd"}
    # Select on A-C; D is a separate development validation set.
    train = [r for s in "abc" for r in sets[s]]
    screens = []
    for threshold in (0.4,0.65):
        resolver.threshold = threshold
        scores = evaluate(train,resolver)
        screens.append((threshold,scores))
        print(json.dumps({"screen_threshold":threshold,"metrics":scores}),flush=True)
    # Fixed selection: favor complete coverage, then fewer extra characters.
    best = max(screens,key=lambda row:(row[1]["fully_hidden"],-row[1]["extra_nonspace_chars"]))
    resolver.threshold = best[0]
    print(json.dumps({"validation_threshold":best[0],"metrics":evaluate(sets["d"],resolver)}),flush=True)
