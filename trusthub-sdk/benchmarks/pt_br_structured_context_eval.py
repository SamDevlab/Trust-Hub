"""CP228/229 diagnostic: test localized structured rules, never use set E.

Reused Portuguese data informed the hypothesis, so it is not independent.
The new small synthetic controls test intended rule behavior, not generalization.
"""
import argparse
import json
import socket
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import exact_identifier_boundaries as boundaries
from overlap_email_integrity import evaluate_doc
from pt_br_structured_context import PortugueseStructuredContext
from trusthub.vault import PatternResolver

ADDED_EXACT = {("PHONE", "pt-br-contact-phone"), ("AMOUNT", "pt-br-private-amount")}


def self_test():
    resolver = PortugueseStructuredContext()
    positives = (
        ("Celular: (00) 00000-0000.", "PHONE", "(00) 00000-0000"),
        ("WhatsApp +55 (00) 0000-0000.", "PHONE", "+55 (00) 0000-0000"),
        ("Telefone de 00 0000-0000.", "PHONE", "00 0000-0000"),
        ("Remuneração mensal: R$ 3.456,78.", "AMOUNT", "R$ 3.456,78"),
        ("Reembolso autorizado de R$ 42,01.", "AMOUNT", "R$ 42,01"),
        ("Dívida em negociação: R$ 900,00.", "AMOUNT", "R$ 900,00"),
    )
    negatives = (
        "Preço de catálogo: R$ 12,50.",
        "O telefone será adquirido por R$ 500,00.",
        "Código de produto (00) 00000-0000.",
        "Desconto. Preço público: R$ 80,00.",
        "Telefone: (00) 00000-00000.",
        "Salário: R$ 12,345.",
        "Celular: (00) 00000-0000-9.",
    )
    for text, kind, value in positives:
        got = list(resolver.find(text))
        assert [(f.kind, text[f.start:f.end]) for f in got] == [(kind, value)]
    for text in negatives:
        assert not list(resolver.find(text)), text
    print("CP228/229: 13 localized rule probes passed", flush=True)


def audit(docs, model):
    rules = PatternResolver(strict=True)
    localized = PortugueseStructuredContext()
    totals = {"baseline": Counter(), "candidate": Counter()}
    kinds = {}
    changed = Counter()
    import re
    for doc in docs:
        text = doc["text"]
        original = list(rules.find(text)) + list(model.find(text))
        extra = list(localized.find(text))
        before = evaluate_doc(doc, original, boundaries.exact_edges)
        with patch.object(boundaries, "EXACT", boundaries.EXACT | ADDED_EXACT):
            after = evaluate_doc(doc, original + extra, boundaries.exact_edges)
        for label, result in (("baseline", before), ("candidate", after)):
            totals[label].update({k:v for k,v in result.items()
                                 if not k.startswith("_") and isinstance(v,int)})
        a,b = before["_redaction_mask"],after["_redaction_mask"]
        changed["docs_with_new_rule_findings"] += int(bool(extra))
        changed["new_findings"] += len(extra)
        changed["lost_nonspace"] += sum(bool(x and not y and not c.isspace())
                                        for x,y,c in zip(a,b,text,strict=True))
        changed["gained_nonspace"] += sum(bool(y and not x and not c.isspace())
                                          for x,y,c in zip(a,b,text,strict=True))
        changed["clean_baseline_changed"] += int(not doc["sensitive"] and any(a))
        changed["clean_candidate_changed"] += int(not doc["sensitive"] and any(b))
        for item in doc["sensitive"]:
            positions = [i for m in re.finditer(re.escape(item["value"]),text)
                         for i in range(*m.span()) if not text[i].isspace()]
            assert positions
            c=kinds.setdefault(item["kind"],Counter())
            c["total"] += 1
            c["baseline_full"] += int(all(a[i] for i in positions))
            c["candidate_full"] += int(all(b[i] for i in positions))
            c["lost_chars"] += sum(bool(a[i] and not b[i]) for i in positions)
    assert sum(c["candidate_full"] for c in kinds.values()) == totals["candidate"]["fully_hidden_values"]
    return {"documents":len(docs),"totals":totals,"changes":changed,"by_kind":kinds}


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
    from local_compact_names import load
    pt=json.loads(Path("benchmarks/corpus/set_pt_br.json").read_text(encoding="utf-8"))
    abcd=load("abcd")
    assert len(pt)==20 and len(abcd)==400
    socket.socket.connect=socket.socket.connect_ex=socket.create_connection=socket.getaddrinfo=block
    compact=LocalCompactNameResolver(a.compact,threads=2)
    gliner=LocalONNXNameResolver(a.gliner,threads=2)
    report={"cp228_229":True,"diagnostic_only":True,"automatic_promotion":False,
            "compact_pt":audit(pt,compact),"gliner_pt":audit(pt,gliner),
            "compact_abcd":audit(abcd,compact),"gliner_abcd":audit(abcd,gliner)}
    payload=json.dumps(report,sort_keys=True)
    print(payload,flush=True)
    a.out.write_text(payload,encoding="utf-8")


if __name__=="__main__":
    main()
