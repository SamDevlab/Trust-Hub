"""Exercise the opt-in resolver with the actual unmodified SDK tokenizer.

Pinned laboratory dependencies are loaded only from a separate checkout.
No monkeypatch of the tokenization algorithm; no set E or held-out claims.
"""
import argparse
import importlib.util
import json
import re
import socket
import sys
from collections import Counter
from pathlib import Path

from trusthub.vault import PatternResolver, SemanticTokenizer, TokenVault
from trusthub.vault.portuguese import PortugueseStructuredResolver


def block(*args, **kwargs):
    raise RuntimeError("Network disabled for inference")


def load_module(path):
    spec = importlib.util.spec_from_file_location("frozen_lab_gliner", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Replay:
    name = "frozen-model-findings"

    def __init__(self, findings):
        self.findings = findings

    def find(self, text):
        return self.findings

    def classify_fields(self, paths):
        return {}


def evaluate(docs, model, attacks, metrics):
    standard = PatternResolver()
    strict = PatternResolver(strict=True)
    local = PortugueseStructuredResolver()
    configs = ("default", "default_pt", "strict_model", "strict_model_pt")
    report = {p: {a: Counter() for a in attacks} for p in configs}
    for doc in docs:
        source = doc["text"]
        positions = [
            {i for m in re.finditer(re.escape(s["value"]), source)
             for i in range(*m.span()) if not source[i].isspace()}
            for s in doc["sensitive"]
        ]
        assert all(positions)
        normal = {}
        for key, wrapper in attacks.items():
            text = wrapper.format(text=source)
            offset = len(wrapper.split("{text}", 1)[0].format())
            assert text[offset:offset+len(source)] == source
            model_findings = Replay(list(model.find(text)))
            for p, resolvers in (
                ("default", [standard]),
                ("default_pt", [standard, local]),
                ("strict_model", [strict, model_findings]),
                ("strict_model_pt", [strict, model_findings, local]),
            ):
                vault = TokenVault()
                output = SemanticTokenizer(vault, resolvers).tokenize(text)
                row = metrics({**doc, "text": text}, text, output, vault)
                mask = row["_redaction_mask"][offset:offset+len(source)]
                full = [all(mask[i] for i in pos) for pos in positions]
                total = report[p][key]
                total.update({k:v for k,v in row.items() if type(v) is int})
                total["changed_clean_source"] += int(not positions and any(mask))
                if key == "none":
                    normal[p] = full
                else:
                    total["normal_full"] += sum(normal[p])
                    total["retained_full"] += sum(a and b for a,b in zip(normal[p],full,strict=True))
    for rows in report.values():
        for key,row in rows.items():
            if key != "none":
                row["full_retention_pct"] = 100*row["retained_full"]/row["normal_full"] if row["normal_full"] else None
    return report


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--gliner", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    root = a.reference.resolve()
    sys.path.insert(0, str(root/"benchmarks"))
    from fool_the_detector import ATTACKS
    from lab_defensive_metrics import redaction_metrics
    module = load_module(root/"src/trusthub/vault/local_onnx_names.py")
    socket.socket.connect = socket.socket.connect_ex = socket.create_connection = socket.getaddrinfo = block
    model = module.LocalONNXNameResolver(a.gliner, threads=2)
    original = json.loads((root/"benchmarks/corpus/set_pt_br.json").read_text(encoding="utf-8"))
    variation = json.loads((root/"benchmarks/cp277_pt_variation.json").read_text(encoding="utf-8"))
    assert len(original)==20 and len(variation)==24
    report = {
        "cp287_288": True,
        "actual_upstream_tokenizer": True,
        "automatic_promotion": False,
        "author_created_reused": True,
        "original_pt": evaluate(original, model, ATTACKS, redaction_metrics),
        "variation": evaluate(variation, model, ATTACKS, redaction_metrics),
    }
    payload = json.dumps(report, sort_keys=True)
    print(payload, flush=True)
    a.out.write_text(payload, encoding="utf-8")


if __name__ == "__main__":
    main()
