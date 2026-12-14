"""Screen organization labels on A-C, then evaluate one fixed candidate on D.

No organization name list; no holdout E access. Use the actual token-budget guard.
"""
import json
import os
import socket
from pathlib import Path

import torch

from trusthub.vault.onnx_names import ONNXNameResolver, _windows
from trusthub.vault.resolvers import Finding
from lab_cp147_gliner import evaluate
from lab_cp147_metric_audit import selftest
from lab_cp150_onnx_runtime import block_network, manifest


class PromptResolver:
    name = "lab-organization-label"

    def __init__(self, engine, organization_label):
        self.engine = engine
        self.label = organization_label

    def find(self, text):
        result = set()
        for offset, segment in _windows(text):
            for ent in self.engine.predict_entities(
                segment, ["person", self.label], threshold=0.4
            ):
                start, end = ent["start"], ent["end"]
                assert type(start) is int and type(end) is int
                assert 0 <= start < end <= len(segment)
                assert segment[start:end] == ent["text"]
                kind = {"person": "PERSON", self.label: "ORG"}[ent["label"]]
                result.add((offset + start, offset + end, kind))
        return [Finding(a, b, kind, self.name) for a, b, kind in sorted(result)]

    def classify_fields(self, paths):
        return {}


def main():
    selftest()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    socket.socket.connect = block_network
    socket.socket.connect_ex = block_network
    socket.create_connection = block_network
    target = Path(os.environ["GLINER_MODEL_PATH"]).parent / "ort-embedding16"
    assert manifest(target) == json.loads((target / "sha256.json").read_text())
    model = ONNXNameResolver(target, threads=2)
    sets = {s: json.loads(Path(f"benchmarks/corpus/set_{s}.json").read_text(
        encoding="utf-8").replace("<join>", "")) for s in "abcd"}
    train = [doc for s in "abc" for doc in sets[s]]
    scores = []
    for label in ("organization", "company", "private company", "private organization"):
        resolver = PromptResolver(model._engine, label)
        result = evaluate(train, resolver)
        scores.append((label, result))
        print(json.dumps({"label": label, "split": "ABC", "metrics": result}), flush=True)
    baseline = scores[0][1]
    eligible = [row for row in scores[1:] if row[1]["full_recall_pct"] >= 95
                and row[1]["extra_values"] < baseline["extra_values"]
                and row[1]["extra_nonspace_chars"] <= baseline["extra_nonspace_chars"]]
    print(json.dumps({"eligible": [row[0] for row in eligible]}), flush=True)
    selected = min(eligible, key=lambda row: (
        row[1]["extra_values"], -row[1]["fully_hidden"]
    ))[0] if eligible else "organization"
    for label in dict.fromkeys(("organization", selected)):
        print(json.dumps({"label": label, "split": "D",
            "metrics": evaluate(sets["d"], PromptResolver(model._engine, label))}), flush=True)


if __name__ == "__main__":
    main()
