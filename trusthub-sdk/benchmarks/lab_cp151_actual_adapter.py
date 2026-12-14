"""Benchmark the actual opt-in SDK adapter using the same pinned ONNX export.

Keep thresholds fixed and measure A-D separately, never E. Each invocation
is a fresh process. Record CPU quota, affinity, memory and package versions.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import resource
import socket
import time
from pathlib import Path

import torch
from trusthub.vault.onnx_names import ONNXNameResolver
from lab_cp147_gliner import evaluate
from lab_cp147_metric_audit import selftest
from lab_cp150_onnx_runtime import block_network, manifest


def cpu_details():
    cpu = next((line.split(":",1)[1].strip()
                for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")), "unknown")
    quota = Path("/sys/fs/cgroup/cpu.max")
    return {"cpu":cpu,"affinity":len(os.sched_getaffinity(0)),
            "cpu_quota":quota.read_text().strip() if quota.exists() else "unknown",
            "packages":{name:importlib.metadata.version(name)
                        for name in ("gliner","onnxruntime","torch","transformers")}}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--threads",type=int,choices=(2,4),required=True)
    args = p.parse_args()
    selftest()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    target = Path(os.environ["GLINER_MODEL_PATH"]).parent/"ort-runtime"
    assert manifest(target) == json.loads((target/"sha256.json").read_text())
    # No network during model load or inference. This guards Python networking;
    # native libraries also run with the HF offline configuration set.
    socket.socket.connect = block_network
    socket.socket.connect_ex = block_network
    socket.create_connection = block_network
    start = time.perf_counter()
    resolver = ONNXNameResolver(target,threads=args.threads,threshold=0.4)
    load_ms = (time.perf_counter()-start)*1000
    probe = "Amelia Finch works at Northwind Robotics in London."
    start = time.perf_counter()
    actual = {(f.kind,f.start,f.end) for f in resolver.find(probe)}
    first_ms = (time.perf_counter()-start)*1000
    assert {("PERSON",0,12),("ORG",22,40)} <= actual
    assert list(resolver.find(" \n\t")) == []
    print(json.dumps({"configuration":args.threads,"load_ms":round(load_ms,3),
                      "first_document_ms":round(first_ms,3),**cpu_details()}),flush=True)
    for s in "abcd":
        docs = json.loads(Path(f"benchmarks/corpus/set_{s}.json").read_text(
            encoding="utf-8").replace("<join>",""))
        metrics = evaluate(docs,resolver)
        print(json.dumps({"threads":args.threads,"split":s,"metrics":metrics,
                          "peak_rss_mib":round(resource.getrusage(
                              resource.RUSAGE_SELF).ru_maxrss/1024,2)}),flush=True)


if __name__ == "__main__":
    main()
