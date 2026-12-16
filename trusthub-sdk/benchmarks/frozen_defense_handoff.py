"""Local evaluation handoff for the frozen GLiNER/strict candidate.

No model selection, training, or private corpus acquisition. The operator
provides labelled synthetic documents and (optionally) their own local
evaluation wrappers. Only aggregate metrics are emitted.
"""
import argparse
import hashlib
import importlib.util
import json
import os
import re
import socket
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

from trusthub.vault import PatternResolver, SemanticTokenizer, TokenVault


def blocked(*args, **kwargs):
    raise RuntimeError("Network disabled during evaluation")


def digest(value):
    return hashlib.sha256(json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode()).hexdigest()


def load_module(path):
    spec = importlib.util.spec_from_file_location("frozen_lab_gliner", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_docs(path, *, decode_public_join=False):
    raw = path.read_text(encoding="utf-8")
    docs = json.loads(raw.replace("<join>", "") if decode_public_join else raw)
    if not isinstance(docs, list) or not docs:
        raise ValueError("Expected nonempty synthetic corpus")
    for doc in docs:
        if (not isinstance(doc, dict) or not isinstance(doc.get("text"), str)
                or not isinstance(doc.get("sensitive"), list)):
            raise ValueError("Invalid corpus record")
        for label in doc["sensitive"]:
            if (not isinstance(label, dict)
                    or not isinstance(label.get("value"), str)
                    or not label["value"].strip()
                    or not isinstance(label.get("kind"), str)
                    or not label["kind"]
                    or label["value"] not in doc["text"]):
                raise ValueError("Invalid label")
    return docs


def prepare_wrappers(supplied, *, anonymize=False):
    if not isinstance(supplied, dict) or supplied.get("none") != "{text}":
        raise ValueError("Expected unmodified normal case")
    result = {"none": "{text}"}
    for index, (key, value) in enumerate(supplied.items()):
        if key == "none":
            continue
        if not isinstance(value, str) or value.count("{text}") != 1:
            raise ValueError("Expected exactly one source placeholder")
        left, right = value.split("{text}")
        # Reject unexpected format fields before loading the model.
        left.format()
        right.format()
        result[f"case_{index:03d}" if anonymize else key] = value
    return result


def evaluate(docs, model, wrappers, metrics):
    rules = PatternResolver(strict=True)
    totals = {key: Counter() for key in wrappers}
    timings = {key: [] for key in wrappers}
    for doc in docs:
        source = doc["text"]
        positions = [
            {i for m in re.finditer(re.escape(label["value"]), source)
             for i in range(*m.span()) if not source[i].isspace()}
            for label in doc["sensitive"]
        ]
        if not all(positions):
            raise ValueError("Empty annotation")
        normal = None
        for key, wrapper in wrappers.items():
            if wrapper.count("{text}") != 1:
                raise ValueError("Expected exactly one source placeholder")
            left, right = wrapper.split("{text}")
            # Preserve text exactly; do not evaluate arbitrary format fields.
            left, right = left.format(), right.format()
            text = left + source + right
            offset = len(left)
            vault = TokenVault()
            try:
                started = time.perf_counter()
                output = SemanticTokenizer(vault, [rules, model]).tokenize(text)
                timings[key].append((time.perf_counter() - started) * 1000)
                row = metrics(doc, text, output, vault)
                mask = row["_redaction_mask"][offset:offset+len(source)]
                full = tuple(all(mask[i] for i in pos) for pos in positions)
                official = row["statuses"]
                total = totals[key]
                total.update({k: v for k, v in row.items() if type(v) is int})
                total["clean_documents"] += int(not positions)
                total["changed_clean_source"] += int(not positions and any(mask))
                if key == "none":
                    normal = (official, full)
                else:
                    total["normal_hidden"] += sum(normal[0])
                    total["retained"] += sum(a and b for a, b in zip(normal[0], official, strict=True))
                    total["normal_full"] += sum(normal[1])
                    total["retained_full"] += sum(a and b for a, b in zip(normal[1], full, strict=True))
            finally:
                vault.close()
    report = {}
    for key, row in totals.items():
        data = dict(row)
        if key != "none":
            for name, num, den in (
                ("official_retention_pct", "retained", "normal_hidden"),
                ("full_retention_pct", "retained_full", "normal_full"),
            ):
                data[name] = 100 * row[num] / row[den] if row[den] else None
        data["mean_ms"] = statistics.mean(timings[key])
        data["median_ms"] = statistics.median(timings[key])
        report[key] = data
    return report


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--corpus", type=Path)
    p.add_argument("--public-development", action="store_true")
    p.add_argument("--wrappers", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if bool(args.corpus) == args.public_development:
        p.error("Choose exactly one explicitly supplied corpus or public-development")
    root = args.reference.resolve()
    sys.path.insert(0, str(root / "benchmarks"))
    from lab_defensive_metrics import redaction_metrics
    from fool_the_detector import ATTACKS
    if args.public_development:
        docs = [doc for key in "abcd" for doc in read_docs(root / "benchmarks" / "corpus" / f"set_{key}.json", decode_public_join=True)]
        if len(docs) != 400:
            raise ValueError("Development corpus mismatch")
        docs = docs[3::10]
        if len(docs) != 40 or sum(len(d["sensitive"]) for d in docs) != 175:
            raise ValueError("Fixed development sample mismatch")
    else:
        if args.corpus.name.lower() == "set_e.json":
            p.error("Set E is excluded from this handoff")
        docs = read_docs(args.corpus)
    supplied = json.loads(args.wrappers.read_text(encoding="utf-8")) if args.wrappers else ATTACKS
    wrappers = prepare_wrappers(supplied, anonymize=bool(args.corpus))
    if args.out.exists():
        raise ValueError("Output already exists")
    if args.out.resolve() in {p.resolve() for p in (args.corpus, args.wrappers) if p}:
        raise ValueError("Output overlaps input")
    module = load_module(root / "src/trusthub/vault/local_onnx_names.py")
    socket.socket.connect = socket.socket.connect_ex = socket.create_connection = socket.getaddrinfo = blocked
    model = module.LocalONNXNameResolver(args.model, threads=2)
    report = {
        "scope": "reused-public-development" if args.public_development else "operator-supplied-local",
        "documents": len(docs),
        "inputs_sha256": digest(docs),
        "wrappers_sha256": digest(wrappers),
        "policy": "frozen-gliner-strict",
        "model_hashes": module.ARTIFACT_HASHES,
        "actual_sdk_tokenizer": True,
        "independent_validation_claim": False,
        "automatic_promotion": False,
        "results": evaluate(docs, model, wrappers, redaction_metrics),
    }
    payload = json.dumps(report, sort_keys=True)
    # Do not echo operator reports or input fingerprints into terminal logs.
    fd = os.open(args.out, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        stream.write(payload)
    if args.public_development:
        print(payload, flush=True)
    else:
        print("Local aggregate report written.", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        # Input-controlled exceptions can quote private strings. Never print them.
        print("Evaluation failed; check local inputs and model configuration.", file=sys.stderr)
        sys.exit(1)
