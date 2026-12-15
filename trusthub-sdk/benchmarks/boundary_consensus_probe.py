"""CP187: agreement between structured views of compact NER.

The alternative view shares the same model logits, not another independent
model. Only development A-C selects configurations; D is diagnostic.
Keep the original frozen candidate and report any protection losses.
"""
import argparse
import json
import socket
from pathlib import Path

from boundary_regularization_probe import evaluate, eligible
from compact_calibration_probe import blocked
from structured_ner_probe import Structured, decode, units, load
from trusthub.vault import AMOUNT_PATTERNS, DEFAULT_PATTERNS, PatternResolver
from trusthub.vault.resolvers import Finding

BASE=("word",2,6,0,False)
GRID=[BASE]+[(mode,bias,cont,limit,drop)
    for mode,bias,cont in (("word",1,4),("word",2,4),("token",1,4),
                            ("token",0,4),("word",1,5),("token",1,5))
    for limit,drop in ((1,False),(2,False),(1,True),(2,True))]


def overlap(a,b,c,d):
    return max(0,min(b,d)-max(a,c))


def consensus(text,rows,config):
    mode,bias,cont,limit,drop=config
    base=decode(text,rows,("word",2,6,1))
    if config==BASE:
        return base
    alternate=decode(text,rows,(mode,bias,cont,0))
    words=units(rows,"word")
    out=[]
    for a,b,k in base:
        peers=[(x,y) for x,y,t in alternate if t==k and overlap(a,b,x,y)]
        relevant=[(x,y,e) for x,y,e in words if a<=x<y<=b]
        if not peers:
            # A disagreement is not automatically a false positive.
            # Only the explicitly experimental drop variant permits removal
            # when even the raw target emission never wins in this span.
            ids=(1,2) if k=="PERSON" else (3,4)
            if drop and relevant and all(max(e[j] for j in ids)<e[0]
                                         for _,_,e in relevant):
                continue
            out.append((a,b,k))
            continue
        left=max(a,min(x for x,_ in peers))
        right=min(b,max(y for _,y in peers))
        # Do not trim inside a tokenizer word, and never split a span.
        covered=[(x,y) for x,y,_ in relevant if overlap(x,y,left,right)]
        if not covered:
            out.append((a,b,k))
            continue
        first,last=covered[0][0],covered[-1][1]
        remove_left=sum(y<=first for x,y,_ in relevant)
        remove_right=sum(x>=last for x,y,_ in relevant)
        if remove_left+remove_right<=limit and overlap(a,b,first,last)*2>=b-a:
            out.append((first,last,k))
        else:
            out.append((a,b,k))
    return out


class Consensus(Structured):
    def from_chunks(self,text,chunks,config):
        spans=set()
        for rows in chunks:
            spans.update(consensus(text,rows,config))
        return [Finding(a,b,k,self.name) for a,b,k in sorted(spans)]


def target(row):
    m=row["metrics"]
    return (m["names_fully_hidden"]*100>=95*m["names_total"]
            and m["legacy_hidden"]*100>=95*m["names_total"])


def main():
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--threads",type=int,default=2)
    args=p.parse_args()
    socket.socket.connect=socket.socket.connect_ex=socket.create_connection=blocked
    detector=Consensus(args.root,"int8",args.threads)
    rules=PatternResolver(DEFAULT_PATTERNS+AMOUNT_PATTERNS,strict=True)
    train,diagnostic=load("abc"),load("d")
    if len(train)!=320 or len(diagnostic)!=80:
        raise ValueError("Corpus mismatch")
    detector.infer("A routine administrative message.")
    cache=[detector.infer(d["text"]) for d in train]
    base,masks=evaluate(detector,rules,train,BASE,cache)
    expected={"names_total":510,"names_fully_hidden":495,"legacy_hidden":496,
              "extra_values":829,"extra_nonspace_chars":8740,"changed_clean_docs":44}
    if any(base["metrics"][k]!=v for k,v in expected.items()):
        print(json.dumps({"consensus_baseline_mismatch":base}),flush=True)
        raise ValueError("CP184 baseline mismatch")
    rows=[]
    for cfg in GRID:
        row,_=evaluate(detector,rules,train,cfg,cache,masks)
        rows.append(row)
        print(json.dumps({"consensus_dev":True,**row,
            "strict_eligible":eligible(row,base),"target_met":target(row)}),flush=True)
    # The strict track preserves every previously protected annotated char.
    strict=[r for r in rows if eligible(r,base)]
    chosen_strict=min(strict,key=lambda r:(r["metrics"]["extra_nonspace_chars"],
        r["metrics"]["extra_values"],-r["metrics"]["names_fully_hidden"]))
    # A separate research-only trade-off track may meet the published
    # percentage threshold while losing some baseline-protected chars.
    # Never silently promote it or present it as an exact preservation fix.
    qualified=[r for r in rows if target(r) and r["metrics"]["extra_values"]<=854
               and r["metrics"]["changed_clean_docs"]<=base["metrics"]["changed_clean_docs"]]
    chosen_target=min(qualified,key=lambda r:(r["metrics"]["extra_nonspace_chars"],
        r["metrics"]["lost_gold_chars"],r["metrics"]["extra_values"],
        -r["metrics"]["names_fully_hidden"])) if qualified else None
    del cache
    diag_base,diag_masks=evaluate(detector,rules,diagnostic,BASE)
    if diag_base["metrics"]["names_fully_hidden"]!=145:
        raise ValueError("CP184 D baseline mismatch")
    selected={}
    for track,chosen in (("strict",chosen_strict),("threshold",chosen_target)):
        if chosen is None:
            continue
        config=tuple(chosen["config"])
        dev,_=evaluate(detector,rules,train,config,baseline=masks)
        if dev["metrics"]!=chosen["metrics"]:
            raise ValueError("Cached/fresh inference mismatch")
        diag,_=evaluate(detector,rules,diagnostic,config,baseline=diag_masks)
        selected[track]={"dev":dev,"diagnostic":diag,
            "diagnostic_target_met":target(diag),"diagnostic_strict":eligible(diag,diag_base)}
    print(json.dumps({"consensus_complete":True,"configurations":len(GRID),
        "strict_eligible":len(strict),"threshold_eligible":len(qualified),
        "dev_baseline":base,"diagnostic_baseline":diag_base,"selected":selected,
        "independent_validation":False,"automatic_promotion":False}),flush=True)


if __name__=="__main__":
    main()
