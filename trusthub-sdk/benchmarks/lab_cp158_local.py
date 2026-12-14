"""Resource-bounded reproduction on ordinary CPU, with progress.
Predeclared sample: every twentieth document in each development split.
Full run is separate, never reads E. No document content is logged.
"""
import argparse
import json
import os
import platform
import resource
import statistics
import time
from collections import Counter
from pathlib import Path

import torch
from trusthub.vault import (
    AMOUNT_PATTERNS, DEFAULT_PATTERNS, PatternResolver, SemanticTokenizer, TokenVault,
)
from trusthub.vault.onnx_names import ONNXNameResolver
from lab_cp147_metric_audit import score_document, selftest
from lab_cp150_onnx_runtime import manifest


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--artifact",type=Path,required=True)
    p.add_argument("--full",action="store_true")
    p.add_argument("--threads",type=int,choices=(1,2),default=1)
    args = p.parse_args()
    selftest()
    assert manifest(args.artifact) == json.loads((args.artifact/"sha256.json").read_text())
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cpu = next((line.split(":",1)[1].strip()
                for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")),"unknown")
    limits = {}
    for key in ("cpu.max","memory.max","memory.swap.max"):
        path = Path("/sys/fs/cgroup") / key
        if path.exists():
            limits[key] = path.read_text().strip()
    t = time.perf_counter()
    resolver = ONNXNameResolver(args.artifact,threads=args.threads)
    load_ms = (time.perf_counter()-t)*1000
    probe = "Amelia Finch works at Northwind Robotics in London."
    assert {("PERSON",0,12),("ORG",22,40)} <= {
        (f.kind,f.start,f.end) for f in resolver.find(probe)}
    print(json.dumps({"cpu":cpu,"platform":platform.platform(),
        "affinity":len(os.sched_getaffinity(0)),"limits":limits,
        "threads":args.threads,"load_ms":round(load_ms,3),
        "full":args.full}),flush=True)
    rules = PatternResolver(DEFAULT_PATTERNS+AMOUNT_PATTERNS,strict=True)
    counts, timings, extra = Counter(), [], 0
    for split in "abcd":
        docs = json.loads(Path(f"benchmarks/corpus/set_{split}.json").read_text(
            encoding="utf-8").replace("<join>",""))
        indices = range(len(docs)) if args.full else range(0,len(docs),20)
        for index in indices:
            doc = docs[index]
            vault = TokenVault()
            t = time.perf_counter()
            output = SemanticTokenizer(vault,[rules,resolver]).tokenize(doc["text"])
            timings.append((time.perf_counter()-t)*1000)
            counts.update(score_document(doc,output,vault))
            labels = [item["value"] for item in doc["sensitive"]]
            extra += sum(not any(v in label or label in v for label in labels)
                         for _,v in vault.known_values())
            if not args.full or len(timings)%20==0:
                print(json.dumps({"progress":len(timings),"split":split,"index":index,
                    "last_ms":round(timings[-1],3),"peak_rss_mib":round(
                    resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,2)}),flush=True)
    assert len(timings)==(400 if args.full else 20)
    print(json.dumps({"complete":True,"full":args.full,"documents":len(timings),
        "metrics":dict(counts),"extra_values":extra,
        "mean_ms":round(statistics.mean(timings),3),
        "p95_ms":round(statistics.quantiles(timings,n=100)[94],3),
        "peak_rss_mib":round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,2)}),
        flush=True)


if __name__=="__main__":
    main()
