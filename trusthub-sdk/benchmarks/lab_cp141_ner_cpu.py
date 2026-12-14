"""CPU-only development benchmark. Never reads holdout set E."""
import json
import statistics
import time
from collections import Counter
from pathlib import Path

import spacy
from trusthub.vault import (
    AMOUNT_PATTERNS, DEFAULT_PATTERNS, PatternResolver,
    SemanticTokenizer, TokenVault,
)
from trusthub.vault.resolvers import Finding
from trusthub.vault.tokens import TOKEN


class NER:
    name = "lab-spacy"

    def __init__(self, model):
        self.nlp = spacy.load(model, enable=["tok2vec", "ner"])
        self.nlp("Warm-up document without personal data.")

    def find(self, text):
        for ent in self.nlp(text).ents:
            if ent.label_ in ("PERSON", "ORG"):
                yield Finding(ent.start_char, ent.end_char, ent.label_, self.name)

    def classify_fields(self, paths):
        return {}


def evaluate(docs, resolvers):
    total, found, extras = Counter(), Counter(), Counter()
    timings = []
    for doc in docs:
        vault = TokenVault()
        started = time.perf_counter()
        clean = SemanticTokenizer(vault, resolvers).tokenize(doc["text"])
        timings.append((time.perf_counter() - started) * 1000)
        assert TOKEN.sub(lambda m: vault.value_of(m.group()) or m.group(), clean) == doc["text"]
        visible = TOKEN.sub(" ", clean)
        for item in doc["sensitive"]:
            total[item["kind"]] += 1
            found[item["kind"]] += item["value"] not in visible
        labels = [item["value"] for item in doc["sensitive"]]
        for kind, value in vault.known_values():
            if not any(value in label or label in value for label in labels):
                extras[kind] += 1
    return total, found, extras, timings


def report(result):
    total, found, extras, timings = result
    count = total["PERSON"] + total["ORG"]
    hidden = found["PERSON"] + found["ORG"]
    return {
        "documents": len(timings),
        "names_hidden": hidden,
        "names_total": count,
        "name_recall_pct": round(100 * hidden / count, 2),
        "by_kind": {k: [found[k], total[k]] for k in ("PERSON", "ORG")},
        "all_hidden": sum(found.values()),
        "all_total": sum(total.values()),
        "extra_values": sum(extras.values()),
        "extra_names": extras["PERSON"] + extras["ORG"],
        "mean_ms": round(statistics.mean(timings), 3),
        "median_ms": round(statistics.median(timings), 3),
        "p95_ms": round(statistics.quantiles(timings, n=100)[94], 3),
    }


if __name__ == "__main__":
    spacy.require_cpu()
    root = Path("benchmarks/corpus")
    docs = {
        name: json.loads((root / f"set_{name}.json").read_text(
            encoding="utf-8").replace("<join>", ""))
        for name in "abcd"
    }
    for model in ("strict", "en_core_web_sm", "en_core_web_md"):
        resolvers = [PatternResolver(DEFAULT_PATTERNS + AMOUNT_PATTERNS, strict=True)]
        if model != "strict":
            resolvers.append(NER(model))
        combined = (Counter(), Counter(), Counter(), [])
        results = {}
        for name, corpus in docs.items():
            result = evaluate(corpus, resolvers)
            results[name] = report(result)
            for target, source in zip(combined, result):
                if isinstance(target, list):
                    target.extend(source)
                else:
                    target.update(source)
        results["combined"] = report(combined)
        print(json.dumps({"model": model, "results": results}), flush=True)
