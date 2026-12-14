"""Compare against upstream LocalModelResolver on D only; never reads E.

Run with a CPU-only Ollama server bound to the loopback interface.
Only aggregate metrics are emitted; any failed document invalidates the run.
"""
import json
import statistics
import time
from collections import Counter
from pathlib import Path

from trusthub.vault import (
    AMOUNT_PATTERNS, DEFAULT_PATTERNS, LocalModelResolver, PatternResolver,
    SemanticTokenizer, TokenVault,
)
from lab_cp147_metric_audit import score_document, selftest


def main():
    selftest()
    docs = json.loads(Path("benchmarks/corpus/set_d.json").read_text(
        encoding="utf-8").replace("<join>", ""))
    rules = PatternResolver(DEFAULT_PATTERNS+AMOUNT_PATTERNS, strict=True)
    model = LocalModelResolver("qwen2.5:7b",timeout=120)
    counts = Counter()
    timings = []
    extra_values = 0
    for i, doc in enumerate(docs,1):
        vault = TokenVault()
        started = time.perf_counter()
        output = SemanticTokenizer(vault,[rules,model]).tokenize(doc["text"])
        timings.append((time.perf_counter()-started)*1000)
        counts.update(score_document(doc,output,vault))
        labels = [item["value"] for item in doc["sensitive"]]
        extra_values += sum(not any(v in label or label in v for label in labels)
                            for _,v in vault.known_values())
        if i%10 == 0:
            print(json.dumps({"progress":i,"of":len(docs),
                              "extra_values":extra_values,"metrics":dict(counts)}),flush=True)
    assert len(timings)==len(docs)==80
    print(json.dumps({"complete":True,"model":"qwen2.5:7b","documents":len(docs),
                      **dict(counts),"extra_values":extra_values,
                      "legacy_recall_pct":round(100*counts["legacy_hidden"]/counts["total"],2),
                      "full_recall_pct":round(100*counts["fully_hidden"]/counts["total"],2),
                      "mean_ms":round(statistics.mean(timings),3),
                      "p95_ms":round(statistics.quantiles(timings,n=100)[94],3)}),flush=True)


if __name__ == "__main__":
    main()
