"""Compare CPU threading without changing weights or decoding.
Run one process per setting to avoid allocator and thread-pool carryover.
Default fixed sample is a diagnostic, not the final corpus qualification.
"""
import argparse
import hashlib
import json
import os
import platform
import statistics
import time
from collections import Counter
from pathlib import Path

from trusthub.vault import AMOUNT_PATTERNS, DEFAULT_PATTERNS, PatternResolver, SemanticTokenizer, TokenVault
from trusthub.vault.local_onnx_names import LocalONNXNameResolver
from local_onnx_names import coverage


class TimedSession:
    def __init__(self, session):
        self.session = session
        self.elapsed = 0.0

    def run(self, *args, **kwargs):
        start = time.perf_counter()
        try:
            return self.session.run(*args, **kwargs)
        finally:
            self.elapsed += time.perf_counter() - start


class Capture:
    def __init__(self, resolver):
        self.resolver = resolver
        self.name = resolver.name
        self.digest = hashlib.sha256()

    def find(self, text):
        results = list(self.resolver.find(text))
        spans = sorted((f.start, f.end, f.kind) for f in results)
        self.digest.update(json.dumps(spans,separators=(",",":")).encode()+b"\n")
        return results

    def classify_fields(self, paths):
        return {}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("artifact", type=Path)
    p.add_argument("--threads",type=int,required=True)
    p.add_argument("--full",action="store_true")
    a=p.parse_args()
    docs=[d for s in "abcd" for d in json.loads(
        Path(f"benchmarks/corpus/set_{s}.json").read_text(
            encoding="utf-8").replace("<join>",""))]
    if len(docs)!=400:
        raise ValueError("Corpus mismatch")
    if not a.full:
        docs=docs[3::16]
    start=time.perf_counter()
    resolver=LocalONNXNameResolver(a.artifact,threads=a.threads)
    load_ms=(time.perf_counter()-start)*1000
    timed=TimedSession(resolver._engine.session)
    resolver._engine.session=timed
    resolver.find("A routine administrative message.")
    timed.elapsed=0.0
    wrapped=Capture(resolver)
    rules=PatternResolver(DEFAULT_PATTERNS+AMOUNT_PATTERNS,strict=True)
    times=[]
    totals=Counter()
    for doc in docs:
        vault=TokenVault()
        start=time.perf_counter()
        output=SemanticTokenizer(vault,[rules,wrapped]).tokenize(doc["text"])
        times.append((time.perf_counter()-start)*1000)
        totals.update(coverage(doc,output,vault))
        labels=[x["value"] for x in doc["sensitive"]]
        totals["extra_values"]+=sum(not any(v in x or x in v for x in labels)
                                   for _,v in vault.known_values())
    digest=wrapped.digest.hexdigest()
    if a.full and (digest!="92181f7e776c61fc45109448cfdd08602033a5cf1af341b5916fb27765214bb6" or totals["names_fully_hidden"]!=638 or totals["extra_values"]!=1064):
        raise ValueError("CP174 parity failed")
    print(json.dumps({"cpu_runtime_probe":True,"threads":a.threads,"documents":len(docs),
        "machine":platform.machine(),"system":platform.system(),"logical_cpus":os.cpu_count(),
        "load_ms":load_ms,"mean_ms":statistics.mean(times),
        "p95_ms":statistics.quantiles(times,n=100)[94],
        "onnx_mean_ms":1000*timed.elapsed/len(docs),
        "findings_sha256":digest,"metrics":dict(totals),
        "full":a.full}),flush=True)


if __name__=="__main__":
    main()
