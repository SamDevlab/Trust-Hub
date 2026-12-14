"""Compare precision-preserving runtime options on A-D only, never E.

Select constant FFN MatMul weights by the pinned backbone's actual dimensions.
No corpus labels are consulted when selecting quantization nodes.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import resource
import re
import shutil
import socket
import time
from pathlib import Path

import onnx
import onnxruntime as ort
import torch
from gliner import GLiNER

from lab_cp147_gliner import SpanNER, evaluate
from lab_cp147_metric_audit import selftest
from lab_cp150_onnx_runtime import block_network, manifest


def prepare(source, target, layers):
    from onnxruntime.quantization import QuantType, quantize_dynamic

    model_path = source / "model.onnx"
    assert manifest(source) == json.loads((source / "sha256.json").read_text())
    config = json.loads((source.parent / "deberta-config/config.json").read_text())
    h, i = int(config["hidden_size"]), int(config["intermediate_size"])
    graph = onnx.load(str(model_path), load_external_data=False).graph
    weights = {w.name: tuple(w.dims) for w in graph.initializer}
    selected = []
    for node in graph.node:
        match = re.fullmatch(
            r"/core/token_rep_layer/bert_layer/model/encoder/layer\.(\d+)/(intermediate|output)/dense/MatMul",
            node.name,
        )
        if (match and int(match.group(1)) < layers and node.op_type == "MatMul"
                and len(node.input) == 2 and weights.get(node.input[1]) in {(h,i),(i,h)}):
            selected.append(node.name)
    assert len(selected) == layers * 2, selected
    # Require a named, unambiguous selection; don't silently quantize everything.
    assert selected and all(selected) and len(set(selected)) == len(selected)
    print(json.dumps({"hidden_size":h,"intermediate_size":i,
                      "selected_ffn_matmuls":selected}),flush=True)
    del graph
    target.mkdir(exist_ok=True)
    for f in source.iterdir():
        if f.is_file() and f.name not in ("model.onnx", "sha256.json"):
            shutil.copy2(f,target/f.name)
    quantize_dynamic(str(model_path),str(target/"model.onnx"),
                     op_types_to_quantize=["MatMul"],
                     nodes_to_quantize=selected,
                     per_channel=True, weight_type=QuantType.QInt8,
                     extra_options={"MatMulConstBOnly":True})
    quantized = onnx.load(str(target/"model.onnx"), load_external_data=False)
    count = sum(n.op_type == "MatMulInteger" for n in quantized.graph.node)
    assert count == layers * 2, count
    print(json.dumps({"integer_matmul_count":count,
                      "source_bytes":model_path.stat().st_size,
                      "quantized_bytes":(target/"model.onnx").stat().st_size}),flush=True)
    (target/"sha256.json").write_text(json.dumps(manifest(target)))


def run(source, backend, split):
    selftest()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    assert manifest(source) == json.loads((source/"sha256.json").read_text())
    config = {"runtime":"onnxruntime","onnx_model_file":"model.onnx"}
    if backend == "openvino":
        config = {"runtime":"openvino","runtime_model_file":"model.onnx",
                  "runtime_options":{"device_name":"CPU","config":{
                      "INFERENCE_NUM_THREADS":2,
                      "PERFORMANCE_HINT":"LATENCY",
                      "INFERENCE_PRECISION_HINT":"f32"}}}
    else:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if backend == "no-arena":
            opts.enable_cpu_mem_arena = False
            opts.enable_mem_pattern = False
        config["session_options"] = opts
    started = time.perf_counter()
    model = GLiNER.from_pretrained(str(source),map_location="cpu",
                                   load_tokenizer=True,local_files_only=True,**config)
    load_ms = (time.perf_counter()-started)*1000
    resolver = SpanNER(model,0.4)
    probe = "Amelia Finch works at Northwind Robotics in London."
    assert {("PERSON",0,12),("ORG",22,40)} <= {
        (f.kind,f.start,f.end) for f in resolver.find(probe)}
    docs = [r for s in split for r in json.loads(
        Path(f"benchmarks/corpus/set_{s}.json").read_text(
            encoding="utf-8").replace("<join>",""))]
    assert len(docs) == (320 if split == "abc" else 80)
    metrics = evaluate(docs,resolver)
    print(json.dumps({"backend":backend,"split":split,"metrics":metrics,
                      "load_ms":round(load_ms,3),
                      "peak_rss_mib":round(resource.getrusage(
                          resource.RUSAGE_SELF).ru_maxrss/1024,2),
                      "runtime_version":importlib.metadata.version(
                          "openvino" if backend=="openvino" else "onnxruntime")}),flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode",choices=("prepare","reference","selective-int8"))
    p.add_argument("--layers",type=int,choices=(2,4,6),default=6)
    p.add_argument("--split",choices=("abc","d"),default="abc")
    args = p.parse_args()
    socket.socket.connect = block_network
    socket.socket.connect_ex = block_network
    socket.create_connection = block_network
    root = Path(os.environ["GLINER_MODEL_PATH"]).parent
    original, quantized = root/"ort-runtime",root/f"ort-encoder-{args.layers}"
    if args.mode == "prepare":
        prepare(original,quantized,args.layers)
    else:
        run(quantized if args.mode=="selective-int8" else original,f"encoder-{args.layers}" if args.mode=="selective-int8" else "reference",args.split)
