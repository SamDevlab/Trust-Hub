"""CP167: aggregate ONNX kernel profiling on development documents A-D.

Profiler overhead is not a production latency estimate. Kernel durations may
overlap; their sum is not wall-clock time. Trace stays in a temporary directory.
"""
import argparse
import gc
import hashlib
import json
import socket
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import onnxruntime as ort

from lab_cp162_calibration import blocked, verify_artifact
from lab_cp165_runtime_profile import detect
from lab_cp160_direct_ort import DirectEngine

EXPECTED = "92181f7e776c61fc45109448cfdd08602033a5cf1af341b5916fb27765214bb6"


def aggregate(events):
    counts = defaultdict(Counter)
    for event in events:
        if event.get("cat") != "Node" or not event.get("name", "").endswith("_kernel_time"):
            continue
        args = event.get("args", {})
        op = args.get("op_name", "unknown")
        provider = args.get("provider", "unknown")
        duration = event.get("dur")
        if not isinstance(duration, (int, float)) or duration < 0:
            raise ValueError("Invalid kernel duration")
        row = counts[(provider, op)]
        row["calls"] += 1
        row["duration_us"] += duration
    return counts


def selfcheck():
    rows = aggregate([
        {"cat": "Node", "name": "a_kernel_time", "dur": 10,
         "args": {"op_name": "MatMul", "provider": "CPUExecutionProvider"}},
        {"cat": "Node", "name": "b_kernel_time", "dur": 20,
         "args": {"op_name": "MatMul", "provider": "CPUExecutionProvider"}},
        {"cat": "Session", "name": "model_run", "dur": 99},
    ])
    assert rows[("CPUExecutionProvider", "MatMul")] == Counter(calls=2, duration_us=30)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("artifact", type=Path)
    args = p.parse_args()
    selfcheck()
    verify_artifact(args.artifact)
    socket.socket.connect = socket.socket.connect_ex = socket.create_connection = blocked
    engine = DirectEngine(args.artifact, threads=2)
    # Release the initial unprofiled session before creating the profiled one.
    del engine.session
    gc.collect()
    with tempfile.TemporaryDirectory(prefix="cp167-") as tmp:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.enable_profiling = True
        opts.profile_file_prefix = str(Path(tmp) / "trace")
        engine.session = ort.InferenceSession(str(args.artifact / "model.onnx"),
            sess_options=opts, providers=["CPUExecutionProvider"])
        digest = hashlib.sha256()
        documents = 0
        # Split profiling into one trace per corpus to bound memory during parsing.
        stats = defaultdict(Counter)
        for s in "abcd":
            if s != "a":
                del engine.session
                gc.collect()
                opts.profile_file_prefix = str(Path(tmp) / ("trace-" + s))
                engine.session = ort.InferenceSession(str(args.artifact / "model.onnx"),
                    sess_options=opts, providers=["CPUExecutionProvider"])
            docs = json.loads(Path(f"benchmarks/corpus/set_{s}.json").read_text(
                encoding="utf-8").replace("<join>", ""))
            for doc in docs:
                spans, _ = detect(engine, doc["text"])
                digest.update(json.dumps(sorted(spans), separators=(",", ":")).encode()+b"\n")
                documents += 1
            trace = Path(engine.session.end_profiling())
            with trace.open(encoding="utf-8") as f:
                events = json.load(f)
            for key, values in aggregate(events).items():
                stats[key].update(values)
            del events
            trace.unlink()
        if documents != 400 or digest.hexdigest() != EXPECTED:
            raise ValueError("CP163 detection parity mismatch")
        total = sum(v["duration_us"] for v in stats.values())
        if total <= 0:
            raise ValueError("No kernel events captured")
        rows = [{"provider": provider, "op": op, "calls": v["calls"],
                 "duration_ms": round(v["duration_us"]/1000, 3),
                 "share_pct": round(100*v["duration_us"]/total, 3)}
                for (provider, op), v in stats.items()]
        rows.sort(key=lambda row: (-row["duration_ms"], row["op"]))
        print(json.dumps({"documents": documents, "threads": 2,
            "findings_sha256": digest.hexdigest(), "profiled_parity": True,
            "kernel_duration_ms": round(total/1000, 3),
            "operators": rows, "kernel_sum_not_wall_time": True}), flush=True)


if __name__ == "__main__":
    main()
