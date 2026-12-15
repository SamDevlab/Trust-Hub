"""CP171: isolate INT4 weight-only sensitivity by FFN projection shape.

Prepare each variant from the original CP163 artifact. Only selected constant
MatMul right operands are quantized. Never modify the source artifact.
"""
import argparse
import json
import shutil
from pathlib import Path

import onnx
from onnx import TensorProto, helper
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
    # Quantize a separate projection graph, not the original control-flow graph.
    # The full-graph quantizer changed the ordering of captured If inputs.
    mini_nodes = []
    mini_inputs = []
    mini_outputs = []
    mini_weights = {}
    for i, node in enumerate(selected):
        input_name = f"cp171_input_{i}"
        output_name = f"cp171_output_{i}"
        mini_nodes.append(helper.make_node("MatMul", [input_name, node.input[1]],
                          [output_name], name=node.name))
        mini_inputs.append(helper.make_tensor_value_info(input_name, TensorProto.FLOAT, [None, shape[0]]))
        mini_outputs.append(helper.make_tensor_value_info(output_name, TensorProto.FLOAT, [None, shape[1]]))
        mini_weights[node.input[1]] = weights[node.input[1]]
    mini = helper.make_model(helper.make_graph(mini_nodes, "cp171-projections",
        mini_inputs, mini_outputs, list(mini_weights.values())),
        opset_imports=list(model.opset_import), ir_version=model.ir_version)
    onnx.checker.check_model(model)
    onnx.checker.check_model(mini)
    config = DefaultWeightOnlyQuantConfig(
        block_size=32, is_symmetric=True, accuracy_level=0,
        quant_format=quant_utils.QuantFormat.QOperator,
        op_types_to_quantize=("MatMul",), bits=4)
    quant = MatMulNBitsQuantizer(
        mini, nodes_to_include=sorted(selected_names), algo_config=config)
    quant.process()
    transformed = quant.model.model
    onnx.checker.check_model(transformed)
    actual = [n for n in transformed.graph.node if n.op_type == "MatMulNBits"]
    by_output = {tuple(n.output): n for n in actual}
    if len(actual) != len(selected) or len(transformed.graph.node) != len(selected):
        raise ValueError("Unexpected projection graph structure")
    occupied = {v.name for v in (*model.graph.input, *model.graph.output,
                                *model.graph.value_info, *model.graph.initializer)}
    for n in nodes:
        occupied.update(n.input)
        occupied.update(n.output)
    replacements = {}
    for i, node in enumerate(selected):
        q = by_output[(f"cp171_output_{i}",)]
        if q.input[0] != f"cp171_input_{i}" or q.domain != "com.microsoft":
            raise ValueError("Unexpected quantized input or domain")
        replacement = onnx.NodeProto()
        replacement.CopyFrom(q)
        replacement.input[0] = node.input[0]
        replacement.output[0] = node.output[0]
        replacement.name = node.name
        replacements[node.name] = replacement
    for weight in transformed.graph.initializer:
        if weight.name in occupied:
            # Existing weights are not allowed to be silently overwritten.
            if weight.name not in weights or weight != weights[weight.name]:
                raise ValueError("Quantized initializer collision")
            continue
        model.graph.initializer.append(weight)
        occupied.add(weight.name)
    for node in model.graph.node:
        if node.name in replacements:
            node.CopyFrom(replacements[node.name])
    # Retain weights referenced anywhere, including nested control-flow graphs.
    def referenced(graph):
        names = {v.name for v in (*graph.input, *graph.output)}
        for node in graph.node:
            names.update(node.input)
            for attr in node.attribute:
                if attr.type == onnx.AttributeProto.GRAPH:
                    names.update(referenced(attr.g))
                elif attr.type == onnx.AttributeProto.GRAPHS:
                    for child in attr.graphs:
                        names.update(referenced(child))
        return names
    used = referenced(model.graph)
    removed = set(mini_weights) - used
    for i in reversed(range(len(model.graph.initializer))):
        if model.graph.initializer[i].name in removed:
            del model.graph.initializer[i]
    for entry in transformed.opset_import:
        existing = next((v for v in model.opset_import if v.domain == entry.domain), None)
        if existing is None:
            model.opset_import.append(entry)
        elif existing.version != entry.version:
            raise ValueError("Unexpected opset change")
    if {tuple(n.output) for n in model.graph.node if n.op_type == "MatMulNBits"} != target_outputs:
        raise ValueError("Unexpected quantized node scope")
    onnx.checker.check_model(model)
    args.target.mkdir(parents=True, exist_ok=False)
    for src in args.source.rglob("*"):
        if src.is_file() and src.relative_to(args.source).as_posix() not in ("model.onnx", "sha256.json"):
            dst = args.target / src.relative_to(args.source)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
    onnx.save_model(model, str(args.target / "model.onnx"), save_as_external_data=True,
                    all_tensors_to_one_file=True, location="model.onnx.data")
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
