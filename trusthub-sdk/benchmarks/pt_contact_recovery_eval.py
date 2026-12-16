"""Evaluate frozen Portuguese rules on additional author-created variation controls.

No training or policy selection on these controls. Use published benchmark
wrappers only. Report source-character retention and normal coverage.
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
from fool_the_detector import ATTACKS
from overlap_email_integrity import evaluate_doc
from pt_br_address_birth import PortugueseAddressBirth
from pt_context_recovery import PortugueseContextRecovery
from pt_contact_recovery import PortugueseContactRecovery, probes
from trusthub.vault import PatternResolver
from trusthub.vault.local_onnx_names import LocalONNXNameResolver


def evaluate(docs,model):
    strict=PatternResolver(strict=True)
    local=PortugueseAddressBirth()
    candidate=PortugueseContextRecovery()
    contact=PortugueseContactRecovery()
    result={p:{a:Counter() for a in ATTACKS} for p in ("strict","localized","recovery","contact")}
    for doc in docs:
        source=doc["text"]
        positions=[]
        for s in doc["sensitive"]:
            pos={i for m in re.finditer(re.escape(s["value"]),source)
                 for i in range(*m.span()) if not source[i].isspace()}
            assert pos
            positions.append(pos)
        normal={}
        for key,wrapper in ATTACKS.items():
            text=wrapper.format(text=source)
            off=len(wrapper.split("{text}",1)[0].format())
            assert text[off:off+len(source)]==source
            baseline=list(strict.find(text))+list(model.find(text))
            old_mask=None
            for policy,findings in (("strict",baseline),("localized",baseline+list(local.find(text))),("recovery",baseline+list(candidate.find(text))),("contact",baseline+list(contact.find(text)))):
                row=evaluate_doc({**doc,"text":text},findings,boundaries.exact_edges)
                mask=row["_redaction_mask"][off:off+len(source)]
                full=[all(mask[i] for i in pos) for pos in positions]
                c=result[policy][key]
                c.update({k:v for k,v in row.items() if not k.startswith("_") and isinstance(v,int)})
                c["source_full"]+=sum(full)
                if policy=="localized":
                    old_mask=mask
                elif policy in ("recovery","contact"):
                    gold=set().union(*positions)
                    c["lost_vs_localized"]+=sum(bool(old_mask[i] and not mask[i]) for i in gold)
                    c["gained_vs_localized"]+=sum(bool(mask[i] and not old_mask[i]) for i in gold)
                for label,pos,ok in zip(doc["sensitive"],positions,full,strict=True):
                    c["missing_"+label["kind"]]+=sum(not mask[i] for i in pos)
                    c["full_"+label["kind"]]+=int(ok)
                c["changed_clean_source"]+=int(not positions and any(mask))
                if key=="none":
                    normal[policy]=full
                else:
                    c["normal_full"]+=sum(normal[policy])
                    c["retained_full"]+=sum(a and b for a,b in zip(normal[policy],full,strict=True))
    for p,rows in result.items():
        for a,r in rows.items():
            if a!="none":
                r["full_retention_pct"]=100*r["retained_full"]/r["normal_full"] if r["normal_full"] else None
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--gliner",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    probes()
    docs=json.loads(Path("benchmarks/cp277_pt_variation.json").read_text(encoding="utf-8"))
    original=json.loads(Path("benchmarks/corpus/set_pt_br.json").read_text(encoding="utf-8"))
    assert len(original)==20
    assert len(docs)==24 and sum(not d["sensitive"] for d in docs)==12
    assert sum(len(d["sensitive"]) for d in docs)==15
    socket.socket.connect=socket.socket.connect_ex=socket.create_connection=socket.getaddrinfo=block
    model=LocalONNXNameResolver(a.gliner,threads=2)
    with patch.object(boundaries,"EXACT",boundaries.EXACT|LOCAL_EXACT):
        report={"cp280_contact":True,"author_created":True,"automatic_promotion":False,
                "reused_variation":evaluate(docs,model),"original_pt":evaluate(original,model)}
    payload=json.dumps(report,sort_keys=True)
    print(payload,flush=True)
    a.out.write_text(payload,encoding="utf-8")


if __name__=="__main__":
    main()
