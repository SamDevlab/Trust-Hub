"""Attempt direct OpenVINO conversion, rather than importing the ONNX If graph.
Development data only. No external inference.
"""
import argparse
import json
import os
import resource
import socket
import time
from pathlib import Path

import torch
from gliner import GLiNER

from lab_cp147_gliner import SpanNER, evaluate
from lab_cp147_metric_audit import selftest
from lab_cp150_onnx_runtime import block_network, manifest


def export(path,target):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    model = GLiNER.from_pretrained(str(path),map_location="cpu",
                                   load_tokenizer=True,local_files_only=True)
    model.float()
    model.eval()
    result = model.export_to_openvino(target,compress_to_fp16=True)
    assert Path(result["openvino_path"]).is_file()
    assert Path(result["weights_path"]).is_file()
    (target/"sha256.json").write_text(json.dumps(manifest(target)))
    print(json.dumps({"ir_export_bytes":sum(p.stat().st_size for p in target.rglob("*")
                      if p.is_file())}),flush=True)


def run(target):
    selftest()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    assert manifest(target) == json.loads((target/"sha256.json").read_text())
    started = time.perf_counter()
    model = GLiNER.from_pretrained(str(target),runtime="openvino",
        runtime_model_file="model.xml",map_location="cpu",local_files_only=True,
        load_tokenizer=True,runtime_options={"device_name":"CPU","config":{
            "INFERENCE_NUM_THREADS":2,"PERFORMANCE_HINT":"LATENCY",
            "INFERENCE_PRECISION_HINT":"f32"}})
    load_ms = (time.perf_counter()-started)*1000
    resolver = SpanNER(model,0.4)
    assert {("PERSON",0,12),("ORG",22,40)} <= {
        (f.kind,f.start,f.end) for f in resolver.find(
        "Amelia Finch works at Northwind Robotics in London.")}
    docs = [r for s in "abcd" for r in json.loads(
        Path(f"benchmarks/corpus/set_{s}.json").read_text(
            encoding="utf-8").replace("<join>",""))]
    assert len(docs)==400
    print(json.dumps({"backend":"openvino-direct-fp16-storage-fp32-compute",
        "load_ms":round(load_ms,3),"metrics":evaluate(docs,resolver),
        "peak_rss_mib":round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,2)}),
        flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode",choices=("export","run"))
    args = p.parse_args()
    socket.socket.connect = block_network
    socket.socket.connect_ex = block_network
    socket.create_connection = block_network
    path = Path(os.environ["GLINER_MODEL_PATH"])
    target = path.parent/"ov-direct"
    if args.mode == "export":
        export(path,target)
    else:
        run(target)
