"""CP212: diagnostic ceiling of the frozen candidate pool.

Gold labels are used ONLY to analyze candidate availability on A-C, never
to produce a deployable resolver, tune the paired reference, or evaluate E.
No raw examples, predictions, selected offsets or weights are serialized.
The union-of-spans ceiling ignores overlap resolution and is optimistic;
the oracle-filtered tokenization additionally measures actual SDK behavior.
"""
import argparse
import json
import re
import socket
from collections import Counter, defaultdict
from pathlib import Path

from compact_electra_complement import ElectraEvidence, Replay
from defensive_resolver_eval import block
from lab_defensive_metrics import redaction_metrics
from learned_identifier_policy import gold_mask
from local_compact_names import REFERENCE, load
from semantic_rule_corroboration import TYPED, view
from trusthub.vault import PatternResolver, SemanticTokenizer, TokenVault
from trusthub.vault.local_onnx_names import LocalONNXNameResolver
from trusthub.vault.resolvers import Finding

POOLS=("strict", "electra-typed", "combined")
FLOORS=(1.0,.95,.80,.50)


def positions(doc,item):
    spans=[m.span() for m in re.finditer(re.escape(item["value"]),doc["text"])]
    if not spans:
        raise ValueError("Missing annotation")
    return [i for a,b in spans for i in range(a,b) if not doc["text"][i].isspace()]


def scores(doc,mask,base=None):
    rows=defaultdict(Counter)
    for item in doc["sensitive"]:
        pos=positions(doc,item)
        if not pos:
            raise ValueError("Empty annotation")
        row=rows[item["kind"]]
        row.update(total=1,any_covered=int(any(mask[i] for i in pos)),
                   fully_covered=int(all(mask[i] for i in pos)),
                   covered_chars=sum(mask[i] for i in pos),total_chars=len(pos))
        if base is not None:
            row["newly_fully_covered"]+=int(all(mask[i] for i in pos)
                                          and not all(base[i] for i in pos))
    return rows


def union_mask(text,base,spans):
    out=bytearray(base)
    for f in spans:
        if not 0<=f.start<f.end<=len(text):
            raise ValueError("Invalid candidate offset")
        out[f.start:f.end]=bytes([1])*(f.end-f.start)
    return out


def filtered(text,gold,base,spans,floor):
    out=[]
    for f in spans:
        chars=[i for i in range(f.start,f.end) if not text[i].isspace()]
        fresh=[i for i in chars if not base[i]]
        if fresh and any(gold[i] for i in fresh) and sum(gold[i] for i in fresh)/len(fresh)>=floor:
            out.append(f)
    return out


def tokenize(doc,rules,names):
    vault=TokenVault()
    output=SemanticTokenizer(vault,[Replay(rules),Replay(names)]).tokenize(doc["text"])
    return redaction_metrics(doc,doc["text"],output,vault)


def merge(dest,rows):
    for kind,r in rows.items():
        dest[kind].update(r)


def sanity():
    text="Abc 123"
    f=Finding(4,7,"NUMBER","synthetic")
    base=bytes(len(text))
    gold=bytearray([0,0,0,0,1,1,1])
    assert filtered(text,gold,base,[f],1.)==[f]
    gold[6]=0
    assert filtered(text,gold,base,[f],1.)==[]
    assert filtered(text,gold,base,[f],.5)==[f]
    assert union_mask(text,base,[f])==bytearray([0,0,0,0,1,1,1])


def main():
    p=argparse.ArgumentParser()
    p.add_argument("gliner",type=Path)
    p.add_argument("electra",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    sanity()
    docs=load("abc")
    exclude={r[0] for r in REFERENCE}
    docs=[d for i,d in enumerate(docs) if i%100 not in exclude]
    if len(docs)!=288:
        raise ValueError("Corpus mismatch")
    socket.socket.connect=socket.socket.connect_ex=socket.create_connection=socket.getaddrinfo=block
    g=LocalONNXNameResolver(a.gliner,threads=2)
    e=ElectraEvidence(a.electra)
    base_total=Counter()
    ceilings={pool:defaultdict(Counter) for pool in ("baseline",*POOLS)}
    oracle={f"{pool}:{floor}":Counter() for pool in POOLS for floor in FLOORS}
    for doc in docs:
        text=doc["text"]
        rules,names,extra,evidence=view(text,g,e)
        base=tokenize(doc,rules,names)
        mask=base["_redaction_mask"]
        gold=gold_mask(doc)
        base_total.update({k:v for k,v in base.items() if type(v) is int})
        merge(ceilings["baseline"],scores(doc,mask))
        typed=[Finding(x,y,k,"diagnostic-electra") for _,x,y,k in evidence if k in TYPED]
        pools={"strict":extra,"electra-typed":typed,"combined":extra+typed}
        for pool,spans in pools.items():
            optimistic=union_mask(text,mask,spans)
            merge(ceilings[pool],scores(doc,optimistic,mask))
            for floor in FLOORS:
                chosen=filtered(text,gold,mask,spans,floor)
                row=tokenize(doc,rules+chosen,names)
                totals=oracle[f"{pool}:{floor}"]
                totals.update({k:v for k,v in row.items() if type(v) is int})
                totals["changed_clean_documents"]+=int(not doc["sensitive"] and bool(any(row["_redaction_mask"])))
                totals["lost_gold"]+=sum(bool(old and not new and sensitive and not ch.isspace())
                    for old,new,sensitive,ch in zip(mask,row["_redaction_mask"],gold,text,strict=True))
    report={"cp212_candidate_ceiling":True,"documents":len(docs),
            "baseline":dict(base_total),
            "by_kind":{pool:{k:dict(v) for k,v in rows.items()} for pool,rows in ceilings.items()},
            "oracle":{k:dict(v) for k,v in oracle.items()},
            "diagnostic_only":True,"deployable":False}
    for pool,rows in ceilings.items():
        print(json.dumps({"cp212_pool":pool,"metrics":dict(sum((Counter(v) for v in rows.values()),Counter())),
                          "by_kind":{k:dict(v) for k,v in rows.items()}}),flush=True)
    for k,v in oracle.items():
        print(json.dumps({"cp212_oracle":k,"metrics":dict(v),"diagnostic_only":True}),flush=True)
    a.out.write_text(json.dumps(report),encoding="utf-8")


if __name__=="__main__":
    main()
