"""Lossless FP16 storage for the large vocabulary embedding table.

Only compress if every weight round-trips exactly to FP32. Keep all arithmetic
and all downstream graph outputs FP32; cast only the selected embedding rows.
Synthetic A-D only, never E. No names or document predictions are cached.
"""
import argparse
import hashlib
import json
import os
import resource
import shutil
import socket
import time
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import torch

from trusthub.vault.onnx_names import ONNXNameResolver
from lab_cp147_gliner import evaluate
from lab_cp147_metric_audit import selftest
from lab_cp150_onnx_runtime import block_network, manifest


def prepare(source,target):
    assert manifest(source) == json.loads((source/"sha256.json").read_text())
    model = onnx.load(str(source/"model.onnx"))
    graph = model.graph
    candidates = [w for w in graph.initializer if w.data_type == TensorProto.FLOAT
                  and len(w.dims) == 2 and w.dims[0] >= 10000 and w.dims[1] >= 128]
    assert len(candidates) == 1, [w.name for w in candidates]
    weight = candidates[0]
    users = [(i,n) for i,n in enumerate(graph.node) if weight.name in n.input]
    assert len(users) == 1
    index,gather = users[0]
    assert gather.op_type == "Gather" and gather.input[0] == weight.name
    assert len(gather.output) == 1
    assert all(a.i == 0 for a in gather.attribute if a.name == "axis")
    assert not any(v.name == weight.name for v in graph.input)
    data = numpy_helper.to_array(weight)
    half = data.astype(np.float16)
    # Check every row; no lossy fallback, no threshold tuning.
    assert np.isfinite(data).all()
    for start in range(0,len(data),2048):
        assert np.array_equal(data[start:start+2048],
                              half[start:start+2048].astype(np.float32)), (
                                  "Embedding weights not exactly representable",start)
    name = weight.name
    weight.CopyFrom(numpy_helper.from_array(half,name=name))
    old_output = gather.output[0]
    temp = old_output + "__cp154_fp16"
    all_names = {v for n in graph.node for v in (*n.input,*n.output)}
    assert temp not in all_names
    gather.output[0] = temp
    graph.node.insert(index+1,helper.make_node("Cast",[temp],[old_output],
                      name="CP154_EmbeddingRowsToFP32",to=TensorProto.FLOAT))
    target.mkdir(exist_ok=False)
    for f in source.iterdir():
        if f.is_file() and f.name not in ("model.onnx","sha256.json"):
            shutil.copy2(f,target/f.name)
    onnx.checker.check_model(model)
    onnx.save_model(model,str(target/"model.onnx"))
    (target/"sha256.json").write_text(json.dumps(manifest(target)))
    print(json.dumps({"embedding":name,"shape":list(half.shape),
          "exact_roundtrip":True,"original_bytes":(source/"model.onnx").stat().st_size,
          "compressed_bytes":(target/"model.onnx").stat().st_size}),flush=True)


class DigestResolver:
    """Compare findings without emitting document content."""
    name = "lab-offset-digest"

    def __init__(self,engine):
        self.engine = engine
        self.digest = hashlib.sha256()
        self.count = 0

    def find(self,text):
        found = list(self.engine.find(text))
        encoded = json.dumps(sorted((f.start,f.end,f.kind) for f in found)).encode()
        self.digest.update(len(encoded).to_bytes(8,"big"))
        self.digest.update(encoded)
        self.count += 1
        return found

    def classify_fields(self,paths):
        return {}


def run(target,mode):
    selftest()
    assert manifest(target) == json.loads((target/"sha256.json").read_text())
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    t = time.perf_counter()
    engine = ONNXNameResolver(target,threads=2,threshold=0.4)
    load_ms = (time.perf_counter()-t)*1000
    probe = "Amelia Finch works at Northwind Robotics in London."
    assert {("PERSON",0,12),("ORG",22,40)} <= {
        (f.kind,f.start,f.end) for f in engine.find(probe)}
    docs = [r for s in "abcd" for r in json.loads(
        Path(f"benchmarks/corpus/set_{s}.json").read_text(
            encoding="utf-8").replace("<join>",""))]
    assert len(docs)==400
    resolver = DigestResolver(engine)
    result = evaluate(docs,resolver)
    assert resolver.count == len(docs)
    print(json.dumps({"storage":mode,"metrics":result,"load_ms":round(load_ms,3),
          "peak_rss_mib":round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,2),
          "findings_sha256":resolver.digest.hexdigest()}),flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode",choices=("prepare","reference","compressed"))
    args = p.parse_args()
    socket.socket.connect = block_network
    socket.socket.connect_ex = block_network
    socket.create_connection = block_network
    root = Path(os.environ["GLINER_MODEL_PATH"]).parent
    source,target = root/"ort-runtime",root/"ort-embedding16"
    if args.mode == "prepare":
        prepare(source,target)
    else:
        run(source if args.mode=="reference" else target,args.mode)
