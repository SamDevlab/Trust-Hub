"""CPU-only precision/recall selection experiment. Train on A-C; screen on D.
D is a development validation set, not an independent test. Never read E.
Cached predictions are used only for screening; time actual inference separately.
"""
import json
import random
import time
from collections import Counter
from pathlib import Path

import spacy
import torch
from spacy.training import Example
from spacy.util import fix_random_seed, minibatch

from trusthub.vault import AMOUNT_PATTERNS, DEFAULT_PATTERNS, PatternResolver
from trusthub.vault.resolvers import Finding
from lab_cp141_ner_cpu import evaluate, report
from lab_cp142_transformer_ner import TransformerNER
from lab_cp144_finetune import LocalNER, name_spans
import os


class CachedResolver:
    name = "lab-cached-selection"

    def __init__(self, findings):
        self.findings = findings

    def find(self, text):
        return self.findings[text]

    def classify_fields(self, paths):
        return {}


def conservative(text, findings):
    # General multiword shape rule. Never consult the annotated name values.
    for f in findings:
        words = text[f.start:f.end].split()
        if len(words) >= 2 and all(
            w[0].isupper() or w.lower() in {"of", "the", "and", "de", "van", "von"}
            for w in words if w
        ) and not any(c.isdigit() for c in text[f.start:f.end]):
            yield f


def select_from_predictions(text, adapted, medium, distil, mode):
    if mode == "distil":
        return list(distil)
    if mode == "adapted+distil":
        return [*adapted, *distil]
    if mode == "adapted+distil+conservative":
        return [*adapted, *distil, *conservative(text, medium)]
    if mode == "adapted+distil+medium":
        return [*adapted, *distil, *medium]
    if mode == "medium+distil":
        return [*medium, *distil]
    raise ValueError(mode)


if __name__ == "__main__":
    spacy.require_cpu()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    fix_random_seed(1729)
    root = Path("benchmarks/corpus")
    sets = {s: json.loads((root / f"set_{s}.json").read_text(
        encoding="utf-8").replace("<join>", "")) for s in "abcd"}
    train = [r for s in "abc" for r in sets[s]]
    dev = sets["d"]
    nlp = spacy.load("en_core_web_md", enable=["tok2vec", "ner"])
    annotations = [(r["text"], name_spans(nlp, r, Counter())) for r in train]
    optimizer = nlp.resume_training()
    optimizer.learn_rate = 0.0003
    for _ in range(4):
        random.shuffle(annotations)
        for batch in minibatch(annotations, size=8):
            examples = [Example.from_dict(nlp.make_doc(text), {"entities": spans})
                        for text, spans in batch]
            nlp.update(examples, sgd=optimizer, drop=0.15)
    adapted = LocalNER(nlp)
    medium = LocalNER(spacy.load("en_core_web_md", enable=["tok2vec", "ner"]))
    transformer = TransformerNER(os.environ["NER_MODEL_PATH"])
    raw = {}
    for doc in dev:
        text = doc["text"]
        raw[text] = (list(adapted.find(text)), list(medium.find(text)), transformer.pipe(text))
    rules = PatternResolver(DEFAULT_PATTERNS + AMOUNT_PATTERNS, strict=True)
    modes = ("distil", "adapted+distil", "adapted+distil+conservative",
             "adapted+distil+medium", "medium+distil")
    scores = []
    for threshold in (0.5, 0.8, 0.9, 0.95, 0.98):
        transformer.threshold = threshold
        for mode in modes:
            cached = {text: select_from_predictions(text, a, m, transformer.spans(t), mode)
                      for text, (a, m, t) in raw.items()}
            metrics = report(evaluate(dev, [rules, CachedResolver(cached)]))
            # Cached timings are not actual end-to-end measurements.
            for k in ("mean_ms", "median_ms", "p95_ms"):
                del metrics[k]
            scores.append({"mode": mode, "threshold": threshold, **metrics})
    print(json.dumps({"screening": scores}), flush=True)
    # Report the Pareto frontier without claiming a prize qualification.
    frontier = [a for a in scores if not any(
        b["names_hidden"] >= a["names_hidden"] and b["extra_values"] <= a["extra_values"]
        and (b["names_hidden"] > a["names_hidden"] or b["extra_values"] < a["extra_values"])
        for b in scores)]
    print(json.dumps({"frontier": frontier}), flush=True)

    class LiveResolver:
        name = "lab-live-selection"

        def __init__(self, mode, threshold):
            self.mode = mode
            self.threshold = threshold

        def find(self, text):
            transformer.threshold = self.threshold
            a = list(adapted.find(text)) if self.mode.startswith("adapted+") else []
            m = list(medium.find(text)) if "medium" in self.mode or "conservative" in self.mode else []
            t = list(transformer.find(text))
            yield from select_from_predictions(text, a, m, t, self.mode)

        def classify_fields(self, paths):
            return {}

    # Bound runtime: measure two nondominated trade-offs (highest recall and
    # lowest extra count among candidates with >=90% recall, if any).
    best = max(frontier, key=lambda r: (r["names_hidden"], -r["extra_values"]))
    eligible = [r for r in frontier if r["name_recall_pct"] >= 90]
    low = min(eligible or frontier, key=lambda r: (r["extra_values"], -r["names_hidden"]))
    for candidate in [best] if best == low else [best, low]:
        metrics = report(evaluate(dev, [rules, LiveResolver(candidate["mode"], candidate["threshold"])]))
        assert metrics["names_hidden"] == candidate["names_hidden"]
        assert metrics["extra_values"] == candidate["extra_values"]
        print(json.dumps({"live": {"mode": candidate["mode"], "threshold": candidate["threshold"],
                                   **metrics}}), flush=True)
