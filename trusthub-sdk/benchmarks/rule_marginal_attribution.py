"""CP279: actual-vault marginal attribution for rule families.

This differs from CP206's global configuration search: each family is removed
individually from the frozen strict baseline, with actual tokenization and
character-level coverage losses attributed by annotation type. No policy is
chosen, no thresholds are fitted, and no literal document content is logged.
"""
import argparse
import json
import re
import socket
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import exact_identifier_boundaries as boundaries
from compact_segmentation_diagnostic import LOCAL_EXACT
from defensive_resolver_eval import block
from english_contextual_recovery import EXACT_ADDITIONS, recovery
from local_compact_names import REFERENCE, load
from overlap_email_integrity import evaluate_doc
from pt_br_address_birth import PortugueseAddressBirth
from trusthub.vault import PatternResolver
from trusthub.vault.local_onnx_names import LocalONNXNameResolver


def label_positions(doc):
    result=[]
    for item in doc["sensitive"]:
        pos={i for m in re.finditer(re.escape(item["value"]),doc["text"])
             for i in range(*m.span()) if not doc["text"][i].isspace()}
        if not pos:
            raise ValueError("Missing benchmark annotation")
        result.append((item["kind"],pos))
    return result


def delta(doc,base,test,labels):
    text=doc["text"]
    a,b=base["_redaction_mask"],test["_redaction_mask"]
    gold=set().union(*(p for _,p in labels))
    row=Counter()
    kinds={}
    row["lost_sensitive_chars"]=sum(bool(a[i] and not b[i]) for i in gold)
    row["gained_sensitive_chars"]=sum(bool(b[i] and not a[i]) for i in gold)
    row["ordinary_chars_saved"]=sum(bool(a[i] and not b[i]) for i,c in enumerate(text)
                                    if i not in gold and not c.isspace())
    row["ordinary_chars_added"]=sum(bool(b[i] and not a[i]) for i,c in enumerate(text)
                                    if i not in gold and not c.isspace())
    row["extra_values_saved_net"]=base["extra_values"]-test["extra_values"]
    row["full_values_lost_net"]=base["fully_hidden_values"]-test["fully_hidden_values"]
    row["official_values_lost_net"]=base["official_hidden"]-test["official_hidden"]
    row["changed_mask"]=int(a!=b)
    row["clean_restored"]=int(not labels and any(a) and not any(b))
    for kind,p in labels:
        k=kinds.setdefault(kind,Counter())
        k["lost_chars"]+=sum(bool(a[i] and not b[i]) for i in p)
        k["gained_chars"]+=sum(bool(b[i] and not a[i]) for i in p)
        k["full_values_lost"]+=int(all(a[i] for i in p) and not all(b[i] for i in p))
        k["full_values_gained"]+=int(all(b[i] for i in p) and not all(a[i] for i in p))
    return row,kinds


def audit(docs,model,localized=False):
    strict=PatternResolver(strict=True)
    local=PortugueseAddressBirth()
    totals=Counter()
    kinds={}
    families={}
    failures={}
    for doc in docs:
        text=doc["text"]
        findings=list(strict.find(text))+list(model.find(text))
        findings+=list(local.find(text)) if localized else list(recovery(text))
        labels=label_positions(doc)
        base=evaluate_doc(doc,findings,boundaries.exact_edges)
        totals.update({k:v for k,v in base.items() if not k.startswith("_") and isinstance(v,int)})
        raw={i for f in findings for i in range(f.start,f.end)}
        for kind,p in labels:
            c=failures.setdefault(kind,Counter())
            c["values"]+=1
            c["full"]+=int(all(base["_redaction_mask"][i] for i in p))
            c["missing_raw_chars"]+=sum(not base["_redaction_mask"][i] and i not in raw for i in p)
            c["visible_despite_raw_span"]+=sum(not base["_redaction_mask"][i] and i in raw for i in p)
        keys=sorted({(f.kind,f.rule) for f in findings})
        for key in keys:
            family=":".join(key)
            candidate=[f for f in findings if (f.kind,f.rule)!=key]
            test=evaluate_doc(doc,candidate,boundaries.exact_edges)
            row,by_kind=delta(doc,base,test,labels)
            row["documents_with_family"]=1
            families.setdefault(family,Counter()).update(row)
            grouped=kinds.setdefault(family,{})
            for kind,v in by_kind.items():
                grouped.setdefault(kind,Counter()).update(v)
    assert sum(v["values"] for v in failures.values())==totals["official_total"]
    assert sum(v["full"] for v in failures.values())==totals["fully_hidden_values"]
    return {"baseline":totals,"missing_by_kind":failures,"families":families,
            "family_loss_by_kind":kinds,
            "warning":"Marginal effects overlap and must not be summed or treated as independent."}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--gliner",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    docs=load("abcd")
    ex={r[0] for r in REFERENCE}
    abc=[d for i,d in enumerate(docs[:320]) if i%100 not in ex]
    d=[d for i,d in enumerate(docs[320:],320) if i%100 not in ex]
    fresh=json.loads(Path("benchmarks/cp277_pt_variation.json").read_text(encoding="utf-8"))
    assert (len(abc),len(d),len(fresh))==(288,72,24)
    socket.socket.connect=socket.socket.connect_ex=socket.create_connection=socket.getaddrinfo=block
    model=LocalONNXNameResolver(a.gliner,threads=2)
    with patch.object(boundaries,"EXACT",boundaries.EXACT|EXACT_ADDITIONS):
        report={"cp279":True,"abc":audit(abc,model),"d":audit(d,model)}
    with patch.object(boundaries,"EXACT",boundaries.EXACT|LOCAL_EXACT):
        report["pt_variation"]=audit(fresh,model,True)
    report.update({"diagnostic_only":True,"automatic_promotion":False,
                   "paired_reference_excluded":40})
    payload=json.dumps(report,sort_keys=True)
    print(payload,flush=True)
    a.out.write_text(payload,encoding="utf-8")


if __name__=="__main__":
    main()
