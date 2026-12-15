"""CP223: attribute Portuguese redaction to frozen rules, model and integration.

Reused development corpus only. Aggregate diagnostics, no tuning or promotion.
"""
import argparse
import hashlib
import json
import re
import socket
import time
from collections import Counter
from pathlib import Path


def positions(doc):
    text = doc["text"]
    labels = []
    for item in doc["sensitive"]:
        value = item["value"]
        if not value:
            raise ValueError("Empty label")
        matches = list(re.finditer(re.escape(value), text))
        if not matches:
            raise ValueError("Absent label")
        chars = {i for m in matches for i in range(*m.span()) if not text[i].isspace()}
        if not chars:
            raise ValueError("Whitespace-only label")
        labels.append((item["kind"], chars))
    return labels


def partition(doc, rules, model, joint):
    text = doc["text"]
    if any(len(mask) != len(text) for mask in (rules, model, joint)):
        raise ValueError("Mask length mismatch")
    labels = positions(doc)
    gold = set().union(*(p for _, p in labels))
    ordinary = set(i for i, c in enumerate(text) if not c.isspace()) - gold
    result = {}
    for name, region in (("sensitive", gold), ("ordinary", ordinary)):
        counts = Counter()
        for i in region:
            r, m, j = bool(rules[i]), bool(model[i]), bool(joint[i])
            counts[f"rules{int(r)}_model{int(m)}_joint{int(j)}"] += 1
        result[name] = dict(counts)
    kinds = {}
    for kind, pos in labels:
        c = kinds.setdefault(kind, Counter())
        c["total"] += 1
        for name, mask in (("rules", rules), ("model", model), ("joint", joint)):
            c[name + "_full"] += int(all(mask[i] for i in pos))
        c["joint_missing_chars"] += sum(not joint[i] for i in pos)
    return result, kinds


def self_test():
    d = {"text": "AB CD!", "sensitive": [{"kind": "PERSON", "value": "AB"}]}
    r, k = partition(d, [1,0,0,1,0,0], [0,1,0,0,1,0], [1,1,0,1,1,1])
    assert r["sensitive"] == {"rules1_model0_joint1": 1, "rules0_model1_joint1": 1}
    assert r["ordinary"] == {"rules1_model0_joint1": 1, "rules0_model1_joint1": 1,
                             "rules0_model0_joint1": 1}
    assert k["PERSON"] == {"total": 1, "rules_full": 0, "model_full": 0,
                           "joint_full": 1, "joint_missing_chars": 0}
    clean = {"text": "X Y", "sensitive": []}
    r, k = partition(clean, [0,0,0], [1,0,0], [0,0,0])
    assert not k and not r["sensitive"] and r["ordinary"]["rules0_model1_joint0"] == 1
    repeated = {"text": "AA AA", "sensitive": [{"kind": "PERSON", "value": "AA"}]}
    _, k = partition(repeated, [1,1,0,0,0], [0,0,0,1,1], [1,1,0,1,0])
    assert k["PERSON"]["joint_full"] == 0 and k["PERSON"]["joint_missing_chars"] == 1
    try:
        partition(clean, [], [], [])
    except ValueError:
        pass
    else:
        raise AssertionError("Unequal masks accepted")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--artifact", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--self-test", action="store_true")
    a = p.parse_args()
    self_test()
    if a.self_test:
        print("CP223 partition regression probes passed")
        return
    if a.artifact is None or a.out is None:
        p.error("--artifact and --out are required")
    from defensive_resolver_eval import block
    from lab_defensive_metrics import redaction_metrics, _summary
    from trusthub.vault import PatternResolver, SemanticTokenizer, TokenVault
    from trusthub.vault.local_compact_names import LocalCompactNameResolver
    raw = Path("benchmarks/corpus/set_pt_br.json").read_bytes()
    docs = json.loads(raw)
    assert len(docs) == 20 and sum(len(d["sensitive"]) for d in docs) == 60
    socket.socket.connect = socket.socket.connect_ex = socket.create_connection = socket.getaddrinfo = block
    model = LocalCompactNameResolver(a.artifact, threads=2)
    strict = PatternResolver(strict=True)
    groups = {"rules": [strict], "model": [model], "joint": [strict, model]}
    rows = {name: [] for name in groups}
    parts = {"sensitive": Counter(), "ordinary": Counter()}
    by_kind = {}
    for doc in docs:
        masks = {}
        for name, resolvers in groups.items():
            vault = TokenVault()
            start = time.perf_counter()
            output = SemanticTokenizer(vault, resolvers).tokenize(doc["text"])
            elapsed = (time.perf_counter() - start) * 1000
            metrics = redaction_metrics(doc, doc["text"], output, vault)
            masks[name] = metrics["_redaction_mask"]
            rows[name].append({**metrics, "elapsed_ms": elapsed})
        regions, kinds = partition(doc, masks["rules"], masks["model"], masks["joint"])
        for key, counts in regions.items():
            parts[key].update(counts)
        for kind, counts in kinds.items():
            by_kind.setdefault(kind, Counter()).update(counts)
    summaries = {name: _summary(records) for name, records in rows.items()}
    for region, metric in (("sensitive", "sensitive_chars_hidden"), ("ordinary", "extra_nonspace_chars")):
        for name in groups:
            total = sum(v for k, v in parts[region].items() if name + "1" in k)
            assert total == summaries[name]["metrics"][metric], (region, name, total)
    assert sum(c["joint_full"] for c in by_kind.values()) == summaries["joint"]["metrics"]["fully_hidden_values"]
    report = {"cp223": True, "input_sha256": hashlib.sha256(raw).hexdigest(),
              "diagnostic_only": True, "automatic_promotion": False,
              "summaries": summaries, "mask_partition": parts, "by_kind": by_kind}
    data = json.dumps(report, sort_keys=True)
    print(data, flush=True)
    a.out.write_text(data, encoding="utf-8")


if __name__ == "__main__":
    main()
