"""Separate ONNX export and deployment inference processes, development A-D only."""
import argparse
import hashlib
import json
import os
import resource
import socket
import time
from pathlib import Path

import onnxruntime as ort
import torch
from gliner import GLiNER
from lab_cp147_gliner import SpanNER, evaluate, chunks
from lab_cp147_metric_audit import selftest


def block_network(*args, **kwargs):
    raise RuntimeError("Network is forbidden during offline benchmark")


def manifest(root):
    hashes = {}
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.name != "sha256.json":
            with p.open("rb") as stream:
                hashes[str(p.relative_to(root))] = hashlib.file_digest(stream, "sha256").hexdigest()
    return hashes


def export(path, target):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    model = GLiNER.from_pretrained(str(path), map_location="cpu",
                                   load_tokenizer=True, local_files_only=True)
    model.float()
    model.eval()
    result = model.export_to_onnx(target, quantize=False)
    assert Path(result["onnx_path"]).is_file()
    assert not list(target.rglob("*.safetensors"))
    assert not list(target.rglob("*.bin"))
    hashes = manifest(target)
    (target/"sha256.json").write_text(json.dumps(hashes, indent=2))
    print(json.dumps({"export_files":len(hashes),
                      "export_bytes":sum(p.stat().st_size for p in target.rglob("*") if p.is_file()),
                      "onnx_sha256":hashes["model.onnx"]}),flush=True)


def run(target, threads):
    selftest()
    assert manifest(target) == json.loads((target/"sha256.json").read_text())
    assert not list(target.rglob("*.safetensors"))
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    t = time.perf_counter()
    model = GLiNER.from_pretrained(str(target), runtime="onnxruntime",
                                   onnx_model_file="model.onnx",
                                   session_options=options, map_location="cpu",
                                   local_files_only=True, load_tokenizer=True)
    load_ms = (time.perf_counter()-t)*1000
    resolver = SpanNER(model,0.4)
    sentence = "Amelia Finch works at Northwind Robotics in London."
    t = time.perf_counter()
    findings = {(f.kind,f.start,f.end) for f in resolver.find(sentence)}
    first_ms = (time.perf_counter()-t)*1000
    assert {("PERSON",0,12),("ORG",22,40)} <= findings
    assert list(resolver.find("")) == []
    text = " ".join("ordinary" for _ in range(250))
    windows = list(chunks(text))
    assert len(windows)>1 and windows[0][0]==0
    assert all(text[a:a+len(s)]==s for a,s in windows)
    assert windows[-1][0]+len(windows[-1][1])==len(text)
    docs = [r for s in "abcd" for r in json.loads(
        Path(f"benchmarks/corpus/set_{s}.json").read_text(
            encoding="utf-8").replace("<join>",""))]
    assert len(docs)==400
    result = evaluate(docs,resolver)
    print(json.dumps({"runtime":"onnx-fp32","threads":threads,
                      "load_ms":round(load_ms,3),"first_document_ms":round(first_ms,3),
                      "peak_rss_mib":round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,2),
                      "network":"python_socket_blocked",
                      "metrics":result}),flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode",choices=("export","run"))
    p.add_argument("--threads",type=int,choices=(1,2),default=2)
    args = p.parse_args()
    # Block Python outbound connections for both export and inference.
    # This is not a substitute for OS-level isolation of native libraries.
    socket.socket.connect = block_network
    socket.socket.connect_ex = block_network
    socket.create_connection = block_network
    path = Path(os.environ["GLINER_MODEL_PATH"])
    target = path.parent/"ort-runtime"
    if args.mode=="export":
        export(path,target)
    else:
        run(target,args.threads)
