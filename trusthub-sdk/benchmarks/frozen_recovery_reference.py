"""CP249: frozen recovery candidate vs archived exact Qwen reference.

Evaluation only. No parameter fitting, no set E, no fallback selection on
the reference documents. A failed gate means HOLD, not automatic retuning.
"""
import argparse
import hashlib
import json
import socket
from pathlib import Path
from unittest.mock import patch

import exact_identifier_boundaries as boundaries
from contextual_defense_eval import evaluate
from defensive_resolver_eval import block
from english_contextual_recovery import EXACT_ADDITIONS
from local_compact_names import REFERENCE, load
from trusthub.vault.local_onnx_names import LocalONNXNameResolver


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--gliner",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    docs=load("abcd")
    assert len(docs)==400
    selected=[]
    for shard,digest,*_ in REFERENCE:
        part=docs[shard::100]
        actual=hashlib.sha256(json.dumps(part,ensure_ascii=False,sort_keys=True,
                                separators=(",",":")).encode()).hexdigest()
        assert len(part)==4 and actual==digest
        selected.extend(part)
    assert len(selected)==40 and sum(len(d["sensitive"]) for d in selected)==175
    socket.socket.connect=socket.socket.connect_ex=socket.create_connection=socket.getaddrinfo=block
    model=LocalONNXNameResolver(a.gliner,threads=2)
    # Freeze only the conservative recovery policy before reading results.
    with patch.object(boundaries,"EXACT",boundaries.EXACT|EXACT_ADDITIONS):
        # evaluate expects a strict comparison mask; use a dedicated frozen
        # reference run with only one candidate and its structural baseline.
        with patch("contextual_defense_eval.MODES",("strict","recover")):
            result=evaluate(selected,model,True)["policies"]["recover"]
    reference={"official_total":175,"official_hidden":165,"fully_hidden_values":164,
               "extra_values":60,"extra_nonspace_chars":886}
    normal=result["none"]
    gates={k:normal[k]>=reference[k] for k in ("official_hidden","fully_hidden_values")}
    gates.update({k:normal[k]<=reference[k] for k in ("extra_values","extra_nonspace_chars")})
    gates["official_retention"]=all(r["official_retention_pct"]>=95 for k,r in result.items() if k!="none")
    gates["full_retention"]=all(r["full_retention_pct"]>=95 for k,r in result.items() if k!="none")
    report={"cp249":True,"candidate":"frozen-recover","reference":reference,
            "hash_verified_shards":10,"candidate_results":result,"gates":gates,
            "all_development_gates":all(gates.values()),"independent_validation":False,
            "automatic_promotion":False,"reference_reuse_for_selection":False}
    payload=json.dumps(report,sort_keys=True)
    print(payload,flush=True)
    a.out.write_text(payload,encoding="utf-8")


if __name__=="__main__":
    main()
