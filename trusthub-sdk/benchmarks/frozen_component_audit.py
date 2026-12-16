"""Normal-case component accounting, without selection or tuning.

Only public A-D development documents, excluding the frozen comparison.
Report aggregate counts; no text or per-document findings are emitted.
"""
import argparse
import json
import socket
from collections import Counter
from pathlib import Path

from frozen_defense_handoff import blocked, digest, load_module, read_docs
from trusthub.vault import PatternResolver, SemanticTokenizer, TokenVault


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    import sys
    root = args.reference.resolve()
    sys.path.insert(0, str(root / "benchmarks"))
    from lab_defensive_metrics import redaction_metrics

    docs = [d for k in "abcd" for d in read_docs(
        root / "benchmarks" / "corpus" / f"set_{k}.json",
        decode_public_join=True)]
    if len(docs) != 400:
        raise ValueError("Development corpus mismatch")
    # Exclude all 40 documents in the frozen CP197/200/341 comparison.
    docs = [d for i, d in enumerate(docs) if i % 10 != 3]
    assert len(docs) == 360
    module = load_module(root / "src/trusthub/vault/local_onnx_names.py")
    socket.socket.connect = socket.socket.connect_ex = socket.create_connection = socket.getaddrinfo = blocked
    model = module.LocalONNXNameResolver(args.model, threads=2)
    default, strict = PatternResolver(), PatternResolver(strict=True)
    policies = {
        "default": [default],
        "strict": [strict],
        "model": [model],
        "default_model": [default, model],
        "strict_model": [strict, model],
    }
    totals = {k: Counter() for k in policies}
    extra_kinds = {k: Counter() for k in policies}
    for doc in docs:
        source = doc["text"]
        labels = [s["value"] for s in doc["sensitive"]]
        for key, resolvers in policies.items():
            vault = TokenVault()
            try:
                output = SemanticTokenizer(vault, resolvers).tokenize(source)
                row = redaction_metrics(doc, source, output, vault)
                total = totals[key]
                total.update({k: v for k,v in row.items() if type(v) is int})
                total["clean_documents"] += int(not labels)
                total["changed_clean"] += int(not labels and any(row["_redaction_mask"]))
                for kind, value in vault.known_values():
                    if not any(value in label or label in value for label in labels):
                        extra_kinds[key][kind] += 1
            finally:
                vault.close()
    report = {"documents": len(docs), "excluded_fixed_reference": 40,
              "input_sha256": digest(docs), "selection": False,
              "independent_validation": False,
              "rows": {k: {"counts": dict(v), "extra_by_kind": dict(extra_kinds[k])}
                       for k,v in totals.items()}}
    for k, row in report["rows"].items():
        assert sum(row["extra_by_kind"].values()) == row["counts"]["extra_values"]
    payload = json.dumps(report, sort_keys=True)
    args.out.write_text(payload, encoding="utf-8")
    print(payload, flush=True)


if __name__ == "__main__":
    main()
