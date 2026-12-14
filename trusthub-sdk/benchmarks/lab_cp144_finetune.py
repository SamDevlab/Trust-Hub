"""Exploratory CPU NER adaptation on A-C, with D as validation. Never open E."""
from collections import Counter
import json
import random
import re
from pathlib import Path

import spacy
from spacy.training import Example
from spacy.util import filter_spans, minibatch, fix_random_seed

from trusthub.vault import AMOUNT_PATTERNS, DEFAULT_PATTERNS, PatternResolver
from trusthub.vault.resolvers import Finding
from lab_cp141_ner_cpu import evaluate, report


class LocalNER:
    name = "lab-adapted-ner"

    def __init__(self, nlp):
        self.nlp = nlp

    def find(self, text):
        for ent in self.nlp(text).ents:
            if ent.label_ in ("PERSON", "ORG"):
                yield Finding(ent.start_char, ent.end_char, ent.label_, self.name)

    def classify_fields(self, paths):
        return {}


def name_spans(nlp, record, stats):
    doc = nlp.make_doc(record["text"])
    spans = []
    for item in record["sensitive"]:
        if item["kind"] not in ("PERSON", "ORG"):
            continue
        stats["labels"] += 1
        value = item["value"]
        matches = list(re.finditer(r"(?<!\w)" + re.escape(value) + r"(?!\w)",
                                   doc.text))
        if not matches:
            stats["no_boundary_match"] += 1
        for match in matches:
            span = doc.char_span(*match.span(), label=item["kind"], alignment_mode="strict")
            if span is None:
                stats["unaligned"] += 1
            else:
                spans.append(span)
    selected = filter_spans(spans)
    stats["overlap_dropped"] += len(spans) - len(selected)
    stats["spans"] += len(selected)
    return [(span.start_char, span.end_char, span.label_) for span in selected]


def measure(nlp, docs):
    rules = PatternResolver(DEFAULT_PATTERNS + AMOUNT_PATTERNS, strict=True)
    return report(evaluate(docs, [rules, LocalNER(nlp)]))


def exact_metrics(nlp, docs):
    counts = Counter()
    for record in docs:
        gold = set(name_spans(nlp, record, Counter()))
        predicted = {(e.start_char, e.end_char, e.label_) for e in nlp(record["text"]).ents
                     if e.label_ in ("PERSON", "ORG")}
        counts["tp"] += len(gold & predicted)
        counts["fp"] += len(predicted - gold)
        counts["fn"] += len(gold - predicted)
    tp, fp, fn = (counts[k] for k in ("tp", "fp", "fn"))
    return {"tp": tp, "fp": fp, "fn": fn,
            "precision": round(tp / max(1, tp + fp), 4),
            "recall": round(tp / max(1, tp + fn), 4)}


if __name__ == "__main__":
    spacy.require_cpu()
    fix_random_seed(1729)
    root = Path("benchmarks/corpus")
    sets = {s: json.loads((root / f"set_{s}.json").read_text(
        encoding="utf-8").replace("<join>", "")) for s in "abcd"}
    train = [doc for s in "abc" for doc in sets[s]]
    validation = sets["d"]
    assert len(train) == 320 and len(validation) == 80
    train_names = {i["value"].casefold() for d in train for i in d["sensitive"]
                   if i["kind"] in ("PERSON", "ORG")}
    val_names = {i["value"].casefold() for d in validation for i in d["sensitive"]
                 if i["kind"] in ("PERSON", "ORG")}
    nlp = spacy.load("en_core_web_md", enable=["tok2vec", "ner"])
    stats = Counter()
    annotations = [(r["text"], name_spans(nlp, r, stats)) for r in train]
    print(json.dumps({"data": {"train_docs": len(train), "validation_docs": len(validation),
                               "shared_names": len(train_names & val_names),
                               "unique_validation_names": len(val_names)},
                      "annotation_stats": dict(stats)}), flush=True)
    optimizer = nlp.resume_training()
    optimizer.learn_rate = 0.0003
    for epoch in range(5):
        losses = {}
        if epoch:
            random.shuffle(annotations)
            for batch in minibatch(annotations, size=8):
                examples = [Example.from_dict(nlp.make_doc(text), {"entities": spans})
                            for text, spans in batch]
                nlp.update(examples, sgd=optimizer, drop=0.15, losses=losses)
        print(json.dumps({"epoch": epoch, "losses": {k: float(v) for k, v in losses.items()},
                          "validation": measure(nlp, validation),
                          "exact_spans": exact_metrics(nlp, validation)}), flush=True)

    # Keep the unadapted model as a second independent candidate generator.
    original = spacy.load("en_core_web_md", enable=["tok2vec", "ner"])
    rules = PatternResolver(DEFAULT_PATTERNS + AMOUNT_PATTERNS, strict=True)

    class ConservativeFallback:
        name = "lab-original-fallback"

        def find(self, text):
            # Prefer complete multi-token names, rather than every isolated
            # capitalized word. This is a fixed heuristic, not a name list.
            for ent in original(text).ents:
                if ent.label_ not in ("PERSON", "ORG"):
                    continue
                words = [word for word in ent if word.is_alpha]
                if len(words) >= 2 and all(
                    word.is_title or word.is_upper or word.lower_ in
                    {"of", "the", "and", "de", "van", "von"} for word in words
                ):
                    yield Finding(ent.start_char, ent.end_char, ent.label_, self.name)

        def classify_fields(self, paths):
            return {}

    for mode, extra in [("union", LocalNER(original)),
                        ("conservative", ConservativeFallback())]:
        print(json.dumps({"hybrid": mode, "validation": report(
            evaluate(validation, [rules, LocalNER(nlp), extra]))}), flush=True)
