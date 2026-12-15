"""CP172: defensive Unicode normalization shadow-view experiment.

Uses newly authored synthetic documents only. No corpus E, no name lists in
the detector, and no raw text or model predictions in logs. The normalized
view never replaces original text. This is a diagnostic, not a deployment.
"""
import argparse
import json
import re
import socket
import unicodedata as ud
from collections import Counter, defaultdict
from pathlib import Path

from lab_cp147_metric_audit import actual_mask, score_document, selftest
from lab_cp162_calibration import FixedResolver, blocked, infer, verify_artifact
from lab_cp163_span_refinement import refine
from lab_cp160_direct_ort import DirectEngine
from trusthub.vault import (
    AMOUNT_PATTERNS, DEFAULT_PATTERNS, PatternResolver, SemanticTokenizer, TokenVault,
)

CONFIG = (0.45, 0.4, 1, 0.25, 0.8)


def normalized_view(text):
    """Map every normalized character to a conservative original cluster span.

    Reject cross-cluster compositions instead of guessing offsets. This is
    intentionally not a full Unicode grapheme segmentation implementation.
    """
    clusters = []
    start = 0
    for i in range(1, len(text)):
        if not ud.category(text[i]).startswith("M"):
            clusters.append((start, i))
            start = i
    if text:
        clusters.append((start, len(text)))
    pieces, mapping = [], []
    for a, b in clusters:
        piece = ud.normalize("NFKC", text[a:b])
        if not piece:
            raise ValueError("Empty normalized cluster")
        pieces.append(piece)
        mapping.extend([(a, b)] * len(piece))
    normalized = "".join(pieces)
    if normalized != ud.normalize("NFKC", text):
        raise ValueError("Unsupported cross-cluster composition")
    return normalized, mapping


def project(mapping, start, end):
    if not 0 <= start < end <= len(mapping):
        raise ValueError("Invalid normalized finding")
    return mapping[start][0], mapping[end-1][1]


def selfcheck():
    text = "A e\u0301 \ufb03 Z"
    normalized, mapping = normalized_view(text)
    assert normalized == "A é ffi Z"
    assert project(mapping, 2, 3) == (2, 4)
    assert project(mapping, 4, 7) == (5, 6)
    assert normalized_view("") == ("", [])
    assert normalized_view("Plain")[0] == "Plain"
    try:
        normalized_view("\u1100\u1161")
    except ValueError:
        pass
    else:
        raise AssertionError("Cross-cluster composition not rejected")
    for a, b in ((-1, 1), (1, 1), (0, 100)):
        try:
            project(mapping, a, b)
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid span accepted")


def detect(engine, text):
    spans = set()
    for offset, matches, scores in infer(engine, text):
        spans.update(refine(offset, matches, scores, CONFIG))
    return spans


def metrics(doc, rules, spans):
    vault = TokenVault()
    output = SemanticTokenizer(vault, [rules, FixedResolver(spans)]).tokenize(doc["text"])
    mask = actual_mask(doc["text"], output, vault)
    counts = score_document(doc, output, vault)
    protected = set()
    gold = bytearray(len(doc["text"]))
    for i, item in enumerate(doc["sensitive"]):
        positions = [m.span() for m in re.finditer(re.escape(item["value"]), doc["text"])]
        if not positions:
            raise ValueError("Missing synthetic annotation")
        for a, b in positions:
            gold[a:b] = bytes([1]) * (b-a)
        if all(mask[j] or doc["text"][j].isspace()
               for a, b in positions for j in range(a, b)):
            protected.add(i)
    return counts, mask, protected, gold


def fullwidth(text):
    return "".join(chr(ord(c) + 0xfee0) if 33 <= ord(c) <= 126 else c for c in text)


TRANSFORMS = {
    "clean": lambda t: t,
    "canonical_decomposition": lambda t: ud.normalize("NFD", t),
    "compatibility_width": fullwidth,
    "unicode_space": lambda t: t.replace(" ", "\u00a0"),
}


def synthetic():
    # These are evaluation labels, not inputs to the detector.
    cases = [
        ("Please contact Ana Valença at Brindle Harbor Systems.", "Ana Valença", "Brindle Harbor Systems"),
        ("Émile Laurent reviewed the contract for Silver Fern Analytics.", "Émile Laurent", "Silver Fern Analytics"),
        ("João Ribeiro met Mirela Costa at the office.", "João Ribeiro", None),
        ("The invoice was approved by Livia Duarte of Cedar Finch Labs.", "Livia Duarte", "Cedar Finch Labs"),
        ("Sofia Nogueira spoke with representatives from Alpine Loom Partners.", "Sofia Nogueira", "Alpine Loom Partners"),
        ("The project coordinator is Ingrid Moreau.", "Ingrid Moreau", None),
        ("Camila Reis will join the meeting at Northbridge Design Studio.", "Camila Reis", "Northbridge Design Studio"),
        ("Nicolás Vega signed the agreement with Blue Orchard Research.", "Nicolás Vega", "Blue Orchard Research"),
        ("The meeting is scheduled for next week.", None, None),
        ("Please review the attached document before responding.", None, None),
    ]
    # Explicitly include both people in the third example.
    for index, (text, person, org) in enumerate(cases):
        labels = [{"kind": k, "value": v} for k, v in (("PERSON", person), ("ORG", org)) if v]
        if index == 2:
            labels.append({"kind": "PERSON", "value": "Mirela Costa"})
        yield {"text": text, "sensitive": labels}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("artifact", type=Path)
    args = p.parse_args()
    selfcheck()
    selftest()
    verify_artifact(args.artifact)
    socket.socket.connect = socket.socket.connect_ex = socket.create_connection = blocked
    engine = DirectEngine(args.artifact, threads=2)
    rules = PatternResolver(DEFAULT_PATTERNS + AMOUNT_PATTERNS, strict=True)
    totals = defaultdict(lambda: defaultdict(Counter))
    for original in synthetic():
        clean_protected = None
        for mode, transform in TRANSFORMS.items():
            text = transform(original["text"])
            doc = {"text": text, "sensitive": [
                {"kind": item["kind"], "value": transform(item["value"])}
                for item in original["sensitive"]]}
            raw = detect(engine, text)
            norm, mapping = normalized_view(text)
            union = set(raw)
            if norm != text:
                for a, b, kind in detect(engine, norm):
                    x, y = project(mapping, a, b)
                    union.add((x, y, kind))
            base, old_mask, old_labels, gold = metrics(doc, rules, raw)
            new, new_mask, new_labels, _ = metrics(doc, rules, union)
            if mode == "clean":
                clean_protected = old_labels
            if clean_protected is None:
                raise ValueError("Clean reference must be evaluated first")
            for key, counts, protected in (("raw", base, old_labels), ("shadow", new, new_labels)):
                counts["clean_reference_labels"] = len(clean_protected)
                counts["retained_clean_labels"] = len(clean_protected & protected)
                counts["documents"] = 1
                totals[mode][key].update(counts)
            totals[mode]["shadow"]["lost_previously_protected_chars"] += sum(
                bool(g and b and not a and not c.isspace())
                for g, b, a, c in zip(gold, old_mask, new_mask, text, strict=True))
            totals[mode]["shadow"]["recovered_labels"] += len(new_labels - old_labels)
            totals[mode]["shadow"]["lost_labels"] += len(old_labels - new_labels)
            totals[mode]["shadow"]["additional_inferences"] += int(norm != text)
    if totals["clean"]["raw"]["documents"] != 10:
        raise ValueError("Unexpected synthetic suite size")
    print(json.dumps({"unicode_version": ud.unidata_version,
        "synthetic_cases": 10, "variants": {mode: {k: dict(v) for k, v in rows.items()}
        for mode, rows in totals.items()}, "independent_validation": False,
        "automatic_promotion": False}), flush=True)


if __name__ == "__main__":
    main()
