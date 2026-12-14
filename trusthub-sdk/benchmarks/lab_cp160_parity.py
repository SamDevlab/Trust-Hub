"""Parity gate: actual runtime inputs and resulting offsets must match.

Reference and minimal engine are measured in fresh processes; only synthetic
development documents A-D are read. No per-document content is printed.
"""
import argparse
import hashlib
import json
import resource
import socket
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

from trusthub.vault import (
    AMOUNT_PATTERNS, DEFAULT_PATTERNS, PatternResolver, SemanticTokenizer, TokenVault,
)
from lab_cp147_metric_audit import score_document, selftest
from lab_cp160_direct_ort import DirectResolver, input_digest


def blocked(*args, **kwargs):
    raise RuntimeError("Network disabled during inference")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("reference", "direct"))
    p.add_argument("artifact", type=Path)
    args = p.parse_args()
    selftest()
    root = args.artifact
    expected = json.loads((root/"sha256.json").read_text())
    actual = {}
    for path in root.rglob("*"):
        if path.is_file() and path.name!="sha256.json":
            with path.open("rb") as stream:
                actual[str(path.relative_to(root))] = hashlib.file_digest(stream,"sha256").hexdigest()
    assert actual==expected
    socket.socket.connect = blocked
    socket.socket.connect_ex = blocked
    socket.create_connection = blocked
    inputs, findings = hashlib.sha256(), hashlib.sha256()
    t = time.perf_counter()
    if args.mode=="reference":
        import torch
        from trusthub.vault.onnx_names import ONNXNameResolver
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        resolver=ONNXNameResolver(root,threads=2)
        runtime=resolver._engine._model.model
        original=runtime.run_inference
        def capture(feed):
            inputs.update(bytes.fromhex(input_digest(feed)))
            return original(feed)
        runtime.run_inference=capture
    else:
        assert "torch" not in sys.modules
        resolver=DirectResolver(root,threads=2)
        original=resolver.engine.feed
        def capture(text):
            matches,feed=original(text)
            if feed is not None:
                inputs.update(bytes.fromhex(input_digest(feed)))
            return matches,feed
        resolver.engine.feed=capture
    load_ms=(time.perf_counter()-t)*1000

    class DigestResolver:
        name=resolver.name
        def find(self,text):
            result=list(resolver.find(text))
            findings.update(json.dumps(sorted((f.start,f.end,f.kind) for f in result),
                                      separators=(",",":")).encode()+b"\n")
            return result
        def classify_fields(self,paths):
            return {}

    wrapper=DigestResolver()
    probe="Amelia Finch works at Northwind Robotics in London."
    assert {("PERSON",0,12),("ORG",22,40)} <= {
        (f.kind,f.start,f.end) for f in wrapper.find(probe)}
    assert list(wrapper.find(" \n\t"))==[]
    counts,times,extras=Counter(),[],0
    rules=PatternResolver(DEFAULT_PATTERNS+AMOUNT_PATTERNS,strict=True)
    for s in "abcd":
        docs=json.loads(Path(f"benchmarks/corpus/set_{s}.json").read_text(
            encoding="utf-8").replace("<join>",""))
        for doc in docs:
            vault=TokenVault()
            t=time.perf_counter()
            output=SemanticTokenizer(vault,[rules,wrapper]).tokenize(doc["text"])
            times.append((time.perf_counter()-t)*1000)
            counts.update(score_document(doc,output,vault))
            labels=[item["value"] for item in doc["sensitive"]]
            extras+=sum(not any(v in label or label in v for label in labels)
                        for _,v in vault.known_values())
    assert len(times)==400
    if args.mode=="direct":
        assert not any(name in sys.modules for name in ("torch","transformers","gliner"))
    print(json.dumps({"mode":args.mode,"documents":len(times),"inputs_sha256":inputs.hexdigest(),
        "findings_sha256":findings.hexdigest(),"metrics":dict(counts),"extra_values":extras,
        "mean_ms":round(statistics.mean(times),3),"p95_ms":round(statistics.quantiles(times,n=100)[94],3),
        "load_ms":round(load_ms,3),"peak_rss_mib":round(resource.getrusage(
            resource.RUSAGE_SELF).ru_maxrss/1024,2),"torch_loaded":"torch" in sys.modules}),flush=True)


if __name__=="__main__":
    main()
