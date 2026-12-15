"""CP226: preserve punctuation inside exact identifier findings at overlap edges.

Diagnostic only. No change to resolver ordering, model configuration or
production tokenizer. Never read set E. Reused corpora are not qualification.
"""
import argparse
import json
import socket
from collections import Counter
from pathlib import Path

from trusthub.vault import PatternResolver
from trusthub.vault.resolvers import Finding, GENERIC_KINDS
from overlap_email_integrity import BASELINE, evaluate_doc, mask
from local_compact_names import load

EXACT = frozenset({
    ("EMAIL", "email"), ("PHONE", "phone"), ("PHONE", "phone-international"),
    ("IP", "ipv4"), ("IP", "ipv6"), ("GOVID", "cpf"),
    ("CARD", "card-number"), ("IBAN", "iban"), ("SSN", "ssn"),
})


def exact_edges(text, findings, taken):
    """Keep legacy priority; only retain edge marks backed by exact patterns."""
    exact = bytearray(len(text))
    for f in findings:
        if (f.kind, f.rule) in EXACT:
            exact[f.start:f.end] = b"\1" * (f.end - f.start)
    covered = bytearray(len(text))
    for a, b in taken:
        covered[a:b] = b"\1" * (b - a)
    kept = []
    for f in sorted(findings, key=lambda f: (
        f.kind in GENERIC_KINDS, f.start - f.end, f.start
    )):
        start = covered.find(0, f.start, f.end)
        while start != -1:
            end = covered.find(1, start, f.end)
            end = f.end if end == -1 else end
            covered[start:end] = b"\1" * (end - start)
            if (start, end) != (f.start, f.end):
                while start < end and not (text[start].isalnum() or exact[start]):
                    start += 1
                while end > start and not (text[end - 1].isalnum() or exact[end - 1]):
                    end -= 1
            if start < end:
                kept.append(Finding(start, end, f.kind, f.rule))
            start = covered.find(0, max(start, end), f.end)
    return sorted(kept, key=lambda f: f.start)


def self_test():
    text = "Routine administrative notice for a.b@example.org"
    start = text.index("a.b")
    broad = Finding(0, start + 1, "PERSON", "synthetic")
    email = Finding(start, len(text), "EMAIL", "email")
    old = mask(text, BASELINE(text, [broad, email], []))
    new = mask(text, exact_edges(text, [broad, email], []))
    assert not old[start+1] and all(new[start:])
    assert all(not a or b for a, b in zip(old, new, strict=True))
    assert exact_edges(text, [broad], []) == BASELINE(text, [broad], [])
    fake = Finding(start, len(text), "EMAIL", "model")
    assert exact_edges(text, [broad, fake], []) == BASELINE(text, [broad, fake], [])
    assert not mask(text, exact_edges(text, [broad, email], [(start,start+1)]))[start]
    # Preserve only covered punctuation, not surrounding delimiters.
    text = "Notice for patient. (192.0.2.12)"
    p = text.index("192")
    ip = Finding(p, p+10, "IP", "ipv4")
    span = Finding(0, p+3, "PERSON", "synthetic")
    v = mask(text, exact_edges(text, [span, ip], []))
    assert all(v[p:p+10]) and not v[-1]
    print("CP226 structural regression probes passed", flush=True)


def audit(docs, model):
    strict = PatternResolver(strict=True)
    totals = {"legacy": Counter(), "candidate": Counter()}
    changes = Counter()
    kinds = {}
    import re
    for doc in docs:
        text = doc["text"]
        findings = list(strict.find(text)) + list(model.find(text))
        old = evaluate_doc(doc, findings, BASELINE)
        new = evaluate_doc(doc, findings, exact_edges)
        for name, row in (("legacy", old), ("candidate", new)):
            totals[name].update({k:v for k,v in row.items()
                                 if not k.startswith("_") and isinstance(v,int)})
        a,b = old["_redaction_mask"],new["_redaction_mask"]
        changes["changed_docs"] += int(a != b)
        changes["lost_nonspace"] += sum(bool(x and not y and not c.isspace())
                                        for x,y,c in zip(a,b,text,strict=True))
        changes["gained_nonspace"] += sum(bool(y and not x and not c.isspace())
                                          for x,y,c in zip(a,b,text,strict=True))
        for item in doc["sensitive"]:
            pos = [i for m in re.finditer(re.escape(item["value"]),text)
                   for i in range(*m.span()) if not text[i].isspace()]
            assert pos
            c = kinds.setdefault(item["kind"],Counter())
            c["total"] += 1
            c["legacy_full"] += int(all(a[i] for i in pos))
            c["candidate_full"] += int(all(b[i] for i in pos))
            c["lost_chars"] += sum(bool(a[i] and not b[i]) for i in pos)
    assert changes["lost_nonspace"] == 0
    assert sum(c["candidate_full"] for c in kinds.values()) == totals["candidate"]["fully_hidden_values"]
    return {"documents":len(docs),"totals":totals,"changes":changes,"by_kind":kinds}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--compact",type=Path,required=True)
    p.add_argument("--gliner",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    self_test()
    from defensive_resolver_eval import block
    from trusthub.vault.local_compact_names import LocalCompactNameResolver
    from trusthub.vault.local_onnx_names import LocalONNXNameResolver
    docs=load("abcd")
    pt=json.loads(Path("benchmarks/corpus/set_pt_br.json").read_text(encoding="utf-8"))
    controls=json.loads(Path("benchmarks/cp215_controls.json").read_text(encoding="utf-8"))
    assert len(docs)==400 and len(pt)==20 and len(controls)==16
    socket.socket.connect=socket.socket.connect_ex=socket.create_connection=socket.getaddrinfo=block
    compact=LocalCompactNameResolver(a.compact,threads=2)
    gliner=LocalONNXNameResolver(a.gliner,threads=2)
    report={"cp226":True,"diagnostic_only":True,"automatic_promotion":False,
            "compact_abcd":audit(docs,compact),"compact_pt":audit(pt,compact),
            "gliner_controls":audit(controls,gliner),"gliner_abcd":audit(docs,gliner)}
    payload=json.dumps(report,sort_keys=True)
    print(payload,flush=True)
    a.out.write_text(payload,encoding="utf-8")


if __name__=="__main__":
    main()
