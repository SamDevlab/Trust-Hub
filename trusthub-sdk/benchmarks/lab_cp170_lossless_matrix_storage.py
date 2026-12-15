"""CP170: inventory dense weights and test bit-exact FP16 storage.

Only constant rank-2 FP32 right operands exclusively used by MatMul are
eligible. Restore FP32 before computation. No corpus access in preparation.
This may reduce disk size without improving RSS or runtime after folding.
"""
import argparse
import hashlib
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from lab_cp162_calibration import verify_artifact


def exact_half(array):
    # Bitwise comparison also preserves the sign of zero.
    if array.dtype != np.float32 or not np.isfinite(array).all():
        return False
    with np.errstate(over="ignore", invalid="ignore"):
        for first in range(0, len(array), 512):
            chunk = array[first:first+512]
            restored = chunk.astype(np.float16).astype(np.float32)
            if not np.array_equal(chunk.view(np.uint32), restored.view(np.uint32)):
                return False
    return True


def selfcheck():
    assert exact_half(np.array([[0, -0.0, 0.5, 65504]], dtype=np.float32))
    assert not exact_half(np.array([[0.1]], dtype=np.float32))
    assert not exact_half(np.array([[np.inf]], dtype=np.float32))
    assert not exact_half(np.array([[70000]], dtype=np.float32))


def manifest(root):
    result = {}
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.name != "sha256.json":
            with path.open("rb") as f:
                result[str(path.relative_to(root))] = hashlib.file_digest(f, "sha256").hexdigest()
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("target", type=Path)
    args = p.parse_args()
    selfcheck()
    verify_artifact(args.source)
    model = onnx.load(str(args.source / "model.onnx"), load_external_data=False)
    graph = model.graph
    if any(w.data_location == TensorProto.EXTERNAL for w in graph.initializer):
        raise ValueError("Unexpected external initializer")
    uses = defaultdict(list)
    occupied = {v.name for v in (*graph.input, *graph.output, *graph.value_info, *graph.initializer)}
    for node in graph.node:
        occupied.update(node.input)
        occupied.update(node.output)
        for index, name in enumerate(node.input):
            uses[name].append((node.op_type, index))
    interface = {v.name for v in (*graph.input, *graph.output)}
    stats = Counter()
    rows = []
    casts = []
    for weight in graph.initializer:
        if weight.data_type != TensorProto.FLOAT or len(weight.dims) != 2:
            continue
        array = numpy_helper.to_array(weight)
        stats["fp32_rank2_bytes"] += array.nbytes
        eligible = (weight.name not in interface and uses[weight.name]
                    and all(op == "MatMul" and index == 1 for op, index in uses[weight.name]))
        if not eligible:
            continue
        stats["eligible_bytes"] += array.nbytes
        stats["eligible_matrices"] += 1
        exact = exact_half(array)
        rows.append({"initializer": weight.name, "shape": list(array.shape),
                     "bytes": array.nbytes, "matmul_consumers": len(uses[weight.name]),
                     "exact_half": exact})
        if not exact:
            continue
        name = weight.name
        packed = name + "__cp170_storage16"
        if packed in occupied:
            raise ValueError("Name collision")
        occupied.add(packed)
        half = array.astype(np.float16)
        weight.CopyFrom(numpy_helper.from_array(half, name=packed))
        casts.append(helper.make_node("Cast", [packed], [name],
                     name="CP170Restore_" + str(len(casts)), to=TensorProto.FLOAT))
        stats["compressed_matrices"] += 1
        stats["initializer_bytes_saved"] += half.nbytes
    for node in reversed(casts):
        graph.node.insert(0, node)
    print(json.dumps({"matrix_inventory": rows, "summary": dict(stats)}), flush=True)
    if not casts:
        print(json.dumps({"candidate_created": False, "reason": "no exact candidates"}), flush=True)
        return
    args.target.mkdir(parents=True, exist_ok=False)
    for src in args.source.rglob("*"):
        if src.is_file() and src.relative_to(args.source).as_posix() not in ("model.onnx", "sha256.json"):
            dst = args.target / src.relative_to(args.source)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
    onnx.checker.check_model(model)
    onnx.save_model(model, str(args.target / "model.onnx"))
    (args.target / "sha256.json").write_text(json.dumps(manifest(args.target)), encoding="utf-8")
    verify_artifact(args.target)
    print(json.dumps({"candidate_created": True, "compressed_matrices": len(casts),
        "source_bytes": (args.source / "model.onnx").stat().st_size,
        "candidate_bytes": (args.target / "model.onnx").stat().st_size,
        "exact_weight_roundtrip": True}), flush=True)


if __name__ == "__main__":
    main()
