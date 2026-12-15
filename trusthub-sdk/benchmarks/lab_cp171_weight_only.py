"""CP171: isolate INT4 weight-only sensitivity by FFN projection shape.

Prepare each variant from the original CP163 artifact. Only selected constant
MatMul right operands are quantized. Never modify the source artifact.
"""
import argparse
import json
import shutil
from pathlib import Path

import onnx
from onnx import TensorProto
from onnxruntime.quantization import quant_utils
from onnxruntime.quantization.matmul_nbits_quantizer import (
    DefaultWeightOnlyQuantConfig, MatMulNBitsQuantizer,
)

from lab_cp162_calibration import verify_artifact
from lab_cp170_lossless_matrix_storage import manifest


def main():
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("target", type=Path)
    p.add_argument("--group", choices=("expand", "contract"), required=True)
    args = p.parse_args()
    verify_artifact(args.source)
    model = onnx.load(str(args.source / "model.onnx"))
    weights = {w.name: w for w in model.graph.initializer}
    shape = (768, 3072) if args.group == "expand" else (3072, 768)
    nodes = list(model.graph.node)
    selected = [n for n in nodes if n.op_type == "MatMul" and len(n.input) == 2
                and n.input[1] in weights
                and weights[n.input[1]].data_type == TensorProto.FLOAT
                and tuple(weights[n.input[1]].dims) == shape]
    if not selected or any(not n.name for n in selected):
        raise ValueError("No named target nodes")
    selected_names = {n.name for n in selected}
    if len(selected_names) != len(selected) or any(
            sum(other.name == name for other in nodes) != 1 for name in selected_names):
        raise ValueError("Ambiguous node names")
    target_outputs = {tuple(n.output) for n in selected}
    config = DefaultWeightOnlyQuantConfig(
        block_size=32, is_symmetric=True, accuracy_level=0,
        quant_format=quant_utils.QuantFormat.QOperator,
        op_types_to_quantize=("MatMul",), bits=4)
    quant = MatMulNBitsQuantizer(
        model, nodes_to_exclude=[n.name for n in nodes if n.name not in selected_names],
        nodes_to_include=sorted(selected_names), algo_config=config)
    quant.process()
    transformed = quant.model.model
    actual = [n for n in transformed.graph.node if n.op_type == "MatMulNBits"]
    if len(actual) != len(selected) or {tuple(n.output) for n in actual} != target_outputs:
        raise ValueError("Unexpected quantized node scope")
    args.target.mkdir(parents=True, exist_ok=False)
    for src in args.source.rglob("*"):
        if src.is_file() and src.relative_to(args.source).as_posix() not in ("model.onnx", "sha256.json"):
            dst = args.target / src.relative_to(args.source)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
    quant.model.save_model_to_file(str(args.target / "model.onnx"), True)
    onnx.checker.check_model(str(args.target / "model.onnx"))
    (args.target / "sha256.json").write_text(json.dumps(manifest(args.target)), encoding="utf-8")
    verify_artifact(args.target)
    print(json.dumps({"group": args.group, "selected_nodes": sorted(selected_names),
        "quantized_nodes": len(actual), "bits": 4, "block_size": 32,
        "candidate_bytes": sum(f.stat().st_size for f in args.target.rglob("*") if f.is_file()),
        "source_bytes": sum(f.stat().st_size for f in args.source.rglob("*") if f.is_file()),
        "quality_validated": False}), flush=True)


if __name__ == "__main__":
    main()
