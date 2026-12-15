"""CP176: test ternary weight approximation on qualified local ONNX model.

This is a quality-sensitivity experiment, not a ternary inference backend.
The graph retains FP32 reconstructed weights. Packed size is only the
weight payload for a possible future backend. A-D only, never E.
"""
import argparse
import hashlib
import json
import re
import shutil
import socket
import statistics
import time
from collections import Counter
from pathlib import Path

import numpy as np

from lab_cp147_metric_audit import actual_mask, score_document
from lab_cp162_calibration import blocked, verify_artifact
from lab_cp174_consolidated_resolver import ConsolidatedResolver
from trusthub.vault import (
    AMOUNT_PATTERNS, DEFAULT_PATTERNS, PatternResolver, SemanticTokenizer, TokenVault,
)


def pack(trits):
    flat = np.asarray(trits).reshape(-1)
    if not np.isin(flat, (-1, 0, 1)).all():
        raise ValueError("Invalid ternary digit")
    digits = (flat + 1).astype(np.uint16)
    digits = np.pad(digits, (0, (-len(digits)) % 5), constant_values=1)
    powers = np.array([1, 3, 9, 27, 81], dtype=np.uint16)
    return np.sum(digits.reshape(-1, 5) * powers, axis=1).astype(np.uint8)


def unpack(payload, shape):
    if np.any(payload > 242):
        raise ValueError("Invalid ternary byte")
    powers = np.array([1, 3, 9, 27, 81], dtype=np.uint16)
    digits = ((payload[:, None] // powers) % 3).astype(np.int8) - 1
    return digits.reshape(-1)[:int(np.prod(shape))].reshape(shape)


def quantize(array):
    if array.dtype != np.float32 or array.ndim != 2 or not np.isfinite(array).all():
        raise ValueError("Expected finite rank-2 FP32 weights")
    magnitudes = np.abs(array)
    threshold = 0.7 * magnitudes.mean(axis=0, dtype=np.float64)
    active = (magnitudes >= threshold) & (magnitudes > 0)
    counts = active.sum(axis=0)
    scales = np.divide(np.sum(magnitudes * active, axis=0, dtype=np.float64),
                       counts, out=np.zeros_like(threshold), where=counts > 0).astype(np.float32)
    trits = (np.sign(array) * active).astype(np.int8)
    payload = pack(trits)
    decoded = unpack(payload, trits.shape)
    if not np.array_equal(decoded, trits):
        raise ValueError("Packed ternary round-trip failed")
    reconstructed = decoded.astype(np.float32) * scales
    error = np.linalg.norm((array - reconstructed).astype(np.float64))
    norm = np.linalg.norm(array.astype(np.float64))
    return reconstructed, {
        "weights": int(array.size), "nonzero": int(np.count_nonzero(trits)),
        "fp32_bytes": int(array.nbytes), "packed_payload_bytes": int(payload.nbytes + scales.nbytes),
        "relative_l2_error": float(error/norm) if norm else 0.0,
        "exact_trit_roundtrip": True,
    }


def selfcheck():
    for n in (1, 4, 5, 6, 128):
        x = np.resize(np.array([-1, 0, 1], dtype=np.int8), n)
        assert np.array_equal(x, unpack(pack(x), x.shape))
    x = np.array([[0.0, -2.0], [0.0, 2.0], [0.0, 0.0]], dtype=np.float32)
    y, _ = quantize(x)
    assert np.array_equal(x, y)


def manifest(root):
    result = {}
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.name != "sha256.json":
            with path.open("rb") as f:
                result[str(path.relative_to(root))] = hashlib.file_digest(f, "sha256").hexdigest()
    return result


def prepare(source, target, group):
    import onnx
    from onnx import numpy_helper, TensorProto
    verify_artifact(source)
    model = onnx.load(str(source / "model.onnx"), load_external_data=False)
    onnx.checker.check_model(model)
    graph = model.graph
    weights = {v.name: v for v in graph.initializer}
    selected = []
    for node in graph.node:
        match = re.search(r"/encoder/layer\.(\d+)/output/dense/MatMul$", node.name)
        if node.op_type != "MatMul" or not match:
            continue
        layer = int(match.group(1))
        if layer != 5 and group == "last":
            continue
        if not 0 <= layer < 6 or len(node.input) != 2 or node.input[1] not in weights:
            raise ValueError("Unexpected layer structure")
        weight = weights[node.input[1]]
        if weight.data_type != TensorProto.FLOAT or tuple(weight.dims) != (3072, 768):
            raise ValueError("Unexpected projection dimensions")
        selected.append((layer, weight))
    if len(selected) != (1 if group == "last" else 6):
        raise ValueError("Unexpected selection size")
    if len({w.name for _, w in selected}) != len(selected):
        raise ValueError("Shared target weights")
    rows = []
    for layer, weight in selected:
        array = numpy_helper.to_array(weight)
        restored, row = quantize(array)
        weight.CopyFrom(numpy_helper.from_array(restored, name=weight.name))
        rows.append({"layer": layer, **row})
    target.mkdir(parents=True, exist_ok=False)
    for src in source.rglob("*"):
        if src.is_file() and src.relative_to(source).as_posix() not in ("model.onnx","sha256.json"):
            dst = target / src.relative_to(source)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src,dst)
    onnx.checker.check_model(model)
    onnx.save_model(model,str(target/"model.onnx"))
    (target/"sha256.json").write_text(json.dumps(manifest(target)),encoding="utf-8")
    verify_artifact(target)
    print(json.dumps({"ternary_preparation":group,"matrices":rows,
        "fp32_bytes":sum(x["fp32_bytes"] for x in rows),
        "packed_payload_bytes":sum(x["packed_payload_bytes"] for x in rows),
        "graph_still_fp32":True}),flush=True)


def evaluate(artifact, record, compare):
    socket.socket.connect = socket.socket.connect_ex = socket.create_connection = blocked
    resolver = ConsolidatedResolver(artifact)
    rules = PatternResolver(DEFAULT_PATTERNS + AMOUNT_PATTERNS, strict=True)
    resolver.find("A routine administrative message.")
    baseline = json.loads(record.read_text()) if compare else None
    totals = Counter()
    masks = []
    timings = []
    for s in "abcd":
        docs = json.loads(Path(f"benchmarks/corpus/set_{s}.json").read_text(
            encoding="utf-8").replace("<join>",""))
        for i, doc in enumerate(docs):
            text = doc["text"]
            vault = TokenVault()
            start = time.perf_counter()
            output = SemanticTokenizer(vault,[rules,resolver]).tokenize(text)
            timings.append((time.perf_counter()-start)*1000)
            row = score_document(doc,output,vault)
            labels = [x["value"] for x in doc["sensitive"]]
            row["extra_values"] = sum(not any(v in x or x in v for x in labels)
                                       for _,v in vault.known_values())
            mask = bytes(bool(x) for x in actual_mask(text,output,vault))
            gold = bytearray(len(text))
            for value in labels:
                if not value:
                    raise ValueError("Empty annotation")
                for match in re.finditer(re.escape(value),text):
                    a,b = match.span()
                    gold[a:b] = bytes([1])*(b-a)
            identity = f"{s}:{i}:"+hashlib.sha256(text.encode()).hexdigest()
            if compare:
                prev = baseline[len(masks)]
                if prev["id"] != identity:
                    raise ValueError("Input mismatch")
                old = bytes.fromhex(prev["mask"])
                losses = sum(bool(g and b and not a and not c.isspace())
                             for g,b,a,c in zip(gold,old,mask,text,strict=True))
                gains = sum(bool(g and a and not b and not c.isspace())
                            for g,b,a,c in zip(gold,old,mask,text,strict=True))
                row["lost_gold_chars"] = losses
                row["recovered_gold_chars"] = gains
                row["documents_losing_gold"] = int(losses > 0)
                row["changed_masks"] = int(old != mask)
            masks.append({"id":identity,"mask":mask.hex()})
            totals.update(row)
    if len(masks)!=400:
        raise ValueError("Unexpected corpus size")
    if not compare:
        for k,v in {"total":661,"fully_hidden":638,"legacy_hidden":652,
                    "extra_values":1064,"extra_nonspace_chars":8876}.items():
            if totals[k] != v:
                raise ValueError("CP174 baseline mismatch: "+k)
        record.write_text(json.dumps(masks),encoding="utf-8")
    elif len(baseline)!=len(masks):
        raise ValueError("Baseline count mismatch")
    print(json.dumps({"ternary_evaluation":"candidate" if compare else "baseline",
        "artifact":artifact.name,"documents":len(masks),"metrics":dict(totals),
        "mean_ms":statistics.mean(timings),"p95_ms":statistics.quantiles(timings,n=100)[94],
        "native_ternary_backend":False,"automatic_promotion":False}),flush=True)


def main():
    p=argparse.ArgumentParser()
    sub=p.add_subparsers(dest="action",required=True)
    a=sub.add_parser("prepare")
    a.add_argument("source",type=Path)
    a.add_argument("target",type=Path)
    a.add_argument("--group",choices=("last","all"),required=True)
    b=sub.add_parser("evaluate")
    b.add_argument("artifact",type=Path)
    b.add_argument("record",type=Path)
    b.add_argument("--compare",action="store_true")
    args=p.parse_args()
    selfcheck()
    if args.action=="prepare":
        prepare(args.source,args.target,args.group)
    else:
        evaluate(args.artifact,args.record,args.compare)


if __name__=="__main__":
    main()
