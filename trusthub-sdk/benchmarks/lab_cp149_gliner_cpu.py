"""Reproduce GLiNER accuracy under CPU optimization, with fixed threshold 0.4.

No E access, no name lists, no batching of distinct documents. Measure wall time
of the real tokenizer and inference, not cached predictions.
"""
import argparse
import json
import os
import resource
import time
from pathlib import Path

import torch
from gliner import GLiNER
from lab_cp147_gliner import SpanNER, evaluate
from lab_cp147_metric_audit import selftest


def probe(resolver):
    result = {(f.kind,f.start,f.end) for f in resolver.find(
        "Amelia Finch works at Northwind Robotics in London.")}
    assert {("PERSON",0,12),("ORG",22,40)} <= result, result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--backend",choices=("fp32","int8","onnx"),required=True)
    p.add_argument("--threads",type=int,choices=(1,2),required=True)
    args = p.parse_args()
    selftest()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    path = Path(os.environ["GLINER_MODEL_PATH"])
    assert (path/"model.safetensors").is_file()
    assert not (path/"pytorch_model.bin").exists()
    cpu = next((l.split(":",1)[1].strip() for l in Path("/proc/cpuinfo").read_text().splitlines()
                if l.startswith("model name")), "unknown")
    print(json.dumps({"cpu":cpu,"available_cpus":len(os.sched_getaffinity(0)),
                      "threads":args.threads,"backend":args.backend,
                      "torch":torch.__version__}),flush=True)
    t = time.perf_counter()
    model = GLiNER.from_pretrained(str(path), map_location="cpu", load_tokenizer=True,
                                   local_files_only=True)
    model.float()
    model.eval()
    if args.backend == "int8":
        model.quantize("int8")
        quantized = sum(isinstance(m,torch.ao.nn.quantized.dynamic.Linear)
                        for m in model.modules())
        assert quantized > 0
        print(json.dumps({"quantized_linear_modules":quantized}),flush=True)
    print(json.dumps({"torch_load_ms":round((time.perf_counter()-t)*1000,2)}),flush=True)
    backends = [(args.backend,model)]
    if args.backend == "onnx":
        import onnxruntime as ort
        target = path.parent/"ort-export"
        exported = model.export_to_onnx(target,quantize=True)
        print(json.dumps({"export":exported}),flush=True)
        del backends, model
        backends = []
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = args.threads
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        for kind,key in (("onnx-fp32","onnx_path"),("onnx-int8","quantized_path")):
            file = Path(exported[key])
            assert file.is_file() and file.suffix == ".onnx"
            loaded = GLiNER.from_pretrained(
                str(target), runtime="onnxruntime", onnx_model_file=file.name,
                session_options=opts, map_location="cpu", local_files_only=True,
                load_tokenizer=True)
            backends.append((kind,loaded))
    sets = {s:json.loads(Path(f"benchmarks/corpus/set_{s}.json").read_text(
        encoding="utf-8").replace("<join>","")) for s in "abcd"}
    docs = [r for s in "abcd" for r in sets[s]]
    for kind, model in backends:
        resolver = SpanNER(model,0.4)
        probe(resolver)
        # Same documents, threshold and segmentation as the qualified baseline.
        metrics = evaluate(docs,resolver)
        print(json.dumps({"backend":kind,"threads":args.threads,"metrics":metrics,
                          "peak_rss_mib":round(resource.getrusage(
                              resource.RUSAGE_SELF).ru_maxrss/1024,2)}),flush=True)


if __name__ == "__main__":
    main()
