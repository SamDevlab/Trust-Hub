"""Compare word-aware aggregation with legacy subword spans on A-C, then D.

No access to set E, no corpus-derived names in inference. Cached selection
is scored separately from live CPU latency. All gold comparisons are offline.
"""
import json
import os
import statistics
import time
from collections import Counter
from pathlib import Path

import spacy
import torch
from transformers import pipeline
from trusthub.vault import (
    AMOUNT_PATTERNS, DEFAULT_PATTERNS, PatternResolver, SemanticTokenizer, TokenVault,
)
from lab_cp141_ner_cpu import NER
from lab_cp142_transformer_ner import TransformerNER
from lab_cp146_selective_int8 import WordResolver
from lab_cp147_metric_audit import score_document, selftest


def measure(docs, resolvers):
    totals = Counter()
    times = []
    extras = 0
    for doc in docs:
        vault = TokenVault()
        t = time.perf_counter()
        output = SemanticTokenizer(vault,resolvers).tokenize(doc["text"])
        times.append((time.perf_counter()-t)*1000)
        totals.update(score_document(doc,output,vault))
        labels = [i["value"] for i in doc["sensitive"]]
        extras += sum(not any(v in label or label in v for label in labels)
                      for _,v in vault.known_values())
    return {"documents":len(docs), **dict(totals),
            "legacy_recall_pct":round(100*totals["legacy_hidden"]/totals["total"],2),
            "full_recall_pct":round(100*totals["fully_hidden"]/totals["total"],2),
            "extra_values":extras,
            "mean_ms":round(statistics.mean(times),3),
            "p95_ms":round(statistics.quantiles(times,n=100)[94],3)}


def main():
    selftest()
    spacy.require_cpu()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    root = Path("benchmarks/corpus")
    sets = {s:json.loads((root/f"set_{s}.json").read_text(
        encoding="utf-8").replace("<join>","")) for s in "abcd"}
    train = [r for s in "abc" for r in sets[s]]
    dev = sets["d"]
    medium = NER("en_core_web_md")
    transformer = TransformerNER(os.environ["NER_MODEL_PATH"])
    model = transformer.pipe.model
    tokenizer = transformer.pipe.tokenizer
    rules = PatternResolver(DEFAULT_PATTERNS+AMOUNT_PATTERNS,strict=True)
    strategies = ("simple","first","average","max")
    scored = []
    for strategy in strategies:
        transformer.pipe = pipeline("token-classification",model=model,tokenizer=tokenizer,
                                    aggregation_strategy=strategy,device=-1,stride=64)
        probe = {(f.kind,f.start,f.end) for f in transformer.find(
            "Amelia Finch works at Northwind Robotics in London.")}
        if not {("PERSON",0,12),("ORG",22,40)} <= probe:
            print(json.dumps({"strategy":strategy,"probe":"incomplete",
                              "spans":sorted(probe)}),flush=True)
            continue
        # Hold the decision threshold and spaCy model constant.
        result = measure(train,[rules,WordResolver(medium,transformer)])
        scored.append((strategy,result))
        print(json.dumps({"strategy":strategy,"split":"ABC","metrics":result}),flush=True)
    assert scored, "No strategy passed synthetic probe"
    best = max(scored,key=lambda r:(r[1]["fully_hidden"],-r[1]["extra_nonspace_chars"]))
    for strategy in dict.fromkeys(["simple",best[0]]):
        if strategy not in {row[0] for row in scored}:
            continue
        transformer.pipe = pipeline("token-classification",model=model,tokenizer=tokenizer,
                                    aggregation_strategy=strategy,device=-1,stride=64)
        result = measure(dev,[rules,WordResolver(medium,transformer)])
        print(json.dumps({"strategy":strategy,"split":"D","metrics":result}),flush=True)


if __name__ == "__main__":
    main()
