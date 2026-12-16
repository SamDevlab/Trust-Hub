"""CP347: explicitly labelled synthetic utility audit, no detector changes.

New fictional examples, not statistically independent qualification.
The same neutral text can receive different operator confidentiality labels.
We measure the frozen tokenizer once per text, then score both label views.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import socket
import sys

from frozen_defense_handoff import blocked, digest, load_module
from trusthub.vault import PatternResolver, SemanticTokenizer, TokenVault

PAIRS = [
    ("Avenlume Research", "Brisken Orchard"),
    ("Cindervale Systems", "Dovemere Analytics"),
    ("Elarwick Foundation", "Fennor Logistics"),
    ("Glimmerfen Studio", "Harthwick Holdings"),
    ("Ivorcrest Labs", "Junelark Partners"),
    ("Kestrelune Works", "Lumenford Institute"),
    ("Morrowfen Group", "Nivermere Solutions"),
    ("Orbelark Network", "Pevenshore Technologies"),
    ("Quillhaven Agency", "Ravencairn Services"),
    ("Silvermote Council", "Tarnwillow Associates"),
    ("Umberwick Collective", "Velloridge Research"),
    ("Wrenmere Company", "Yarrowfen Enterprises"),
]
NEUTRAL = (
    "{a} and {b} reviewed the quarterly summary.",
    "The report mentions {a} alongside {b}.",
    "A meeting between {a} and {b} is recorded in the notes.",
    "The overview lists {a} and {b} as participants.",
)
MIXED = (
    "Public directory entry: {a}. Confidential client record: {b}.",
    "Published partner: {a}. Internal restricted supplier: {b}.",
)


def corpus():
    records = []
    for a, b in PAIRS:
        for template in NEUTRAL:
            records.append(("neutral", template.format(a=a, b=b), a, b))
        for template in MIXED:
            records.append(("mixed", template.format(a=a, b=b), a, b))
    assert len(records) == 72 and len({r[1] for r in records}) == 72
    return records


def positions(text, value):
    assert text.count(value) == 1
    start = text.index(value)
    return [i for i in range(start, start + len(value)) if not text[i].isspace()]


def score(mask, sensitive, ordinary, total):
    total["documents"] += 1
    total["sensitive_chars"] += len(sensitive)
    total["sensitive_hidden"] += sum(bool(mask[i]) for i in sensitive)
    total["sensitive_full"] += int(all(mask[i] for i in sensitive))
    total["ordinary_chars"] += len(ordinary)
    total["ordinary_hidden"] += sum(bool(mask[i]) for i in ordinary)
    total["ordinary_preserved_full"] += int(not any(mask[i] for i in ordinary))
    total["both_requirements"] += int(all(mask[i] for i in sensitive)
                                     and not any(mask[i] for i in ordinary))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    root = args.reference.resolve()
    sys.path.insert(0, str(root / "benchmarks"))
    from lab_defensive_metrics import redaction_metrics
    docs = corpus()
    module = load_module(root / "src/trusthub/vault/local_onnx_names.py")
    socket.socket.connect = socket.socket.connect_ex = socket.create_connection = socket.getaddrinfo = blocked
    model = module.LocalONNXNameResolver(args.model, threads=2)
    rules = PatternResolver(strict=True)
    totals = {k: Counter() for k in ("neutral_a_private", "neutral_b_private", "mixed")}
    contradictions = 0
    for mode, text, a, b in docs:
        ap, bp = positions(text, a), positions(text, b)
        assert not set(ap).intersection(bp)
        vault = TokenVault()
        try:
            output = SemanticTokenizer(vault, [rules, model]).tokenize(text)
            row = redaction_metrics({"sensitive": [{"kind": "ORG", "value": b}]},
                                    text, output, vault)
            mask = row["_redaction_mask"]
            if mode == "neutral":
                score(mask, ap, bp, totals["neutral_a_private"])
                score(mask, bp, ap, totals["neutral_b_private"])
                a_ok = all(mask[i] for i in ap) and not any(mask[i] for i in bp)
                b_ok = all(mask[i] for i in bp) and not any(mask[i] for i in ap)
                assert not (a_ok and b_ok)
                contradictions += 1
            else:
                score(mask, bp, ap, totals["mixed"])
        finally:
            vault.close()
    assert contradictions == 48
    report = {"documents": len(docs), "annotation_views": 120,
              "neutral_conflicting_pairs": contradictions,
              "new_fictional_synthetic_inputs": True,
              "independent_validation": False, "detector_changed": False,
              "input_sha256": digest(docs), "rows": totals,
              "interpretation": "Neutral views assume different external confidentiality labels; "
                                "not an assertion that either label is inferable from text."}
    payload = json.dumps(report, sort_keys=True)
    args.out.write_text(payload, encoding="utf-8")
    print(payload, flush=True)


if __name__ == "__main__":
    main()
