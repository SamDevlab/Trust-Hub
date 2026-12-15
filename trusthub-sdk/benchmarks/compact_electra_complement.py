"""CP203: conservative complementary local classifier for defensive detection.

Only add disjoint, high-confidence spans to the frozen compact detector and
SDK default patterns. Select on A-C excluding all 40 reference documents.
No test-specific logic, text disclosure or automatic promotion.
"""
import argparse
import json
import re
import socket
from collections import Counter
from pathlib import Path

import numpy as np

from defensive_resolver_eval import block, evaluate
from electra_pii_probe import Electra, TYPES
from lab_defensive_metrics import redaction_metrics
from local_compact_names import REFERENCE, load
from trusthub.vault import PatternResolver, SemanticTokenizer, TokenVault
from trusthub.vault.local_compact_names import LocalCompactNameResolver
from trusthub.vault.resolvers import Finding

NUMERIC = {"ACCOUNT","ROUTING","CARD","CUSTOMERID","CARDINFO","GOVID","HEALTHID",
           "MRN","SSN","TAXID","OTHERID","PHONE"}
IDENTIFIERS = NUMERIC | {"EMAIL","IP","BIC","SECRET"}
CONTEXTUAL = {"ADDRESS","DOB"}
NAMES = {"PERSON","ORG"}
BASE = ("baseline", 1.0)
CONFIGS = [BASE] + [(group, threshold)
    for group in ("identifiers","contextual","typed","all")
    for threshold in (.95,.90,.80,.70)]
GROUPS = {"identifiers":IDENTIFIERS, "contextual":CONTEXTUAL,
          "typed":IDENTIFIERS|CONTEXTUAL,"all":IDENTIFIERS|CONTEXTUAL|NAMES}


class ElectraEvidence(Electra):
    def __init__(self, root):
        super().__init__(root, "typed")
        self.ids_by_label = {}
        for index, raw in self.labels.items():
            _, _, label = raw.partition("-")
            self.ids_by_label.setdefault(label, []).append(index)

    def proposals(self, text):
        spans = {}
        enc = self.tok.encode(text)
        for chunk in (enc, *enc.overflowing):
            feed = {"input_ids":np.asarray([chunk.ids],dtype=np.int64),
                    "attention_mask":np.asarray([chunk.attention_mask],dtype=np.int64)}
            logits = self.session.run(["logits"],feed)[0]
            if logits.shape != (1,len(chunk.ids),len(self.labels)) or not np.isfinite(logits).all():
                raise ValueError("Invalid logits")
            current = None
            def flush():
                if current is not None:
                    a,b,kind,label,confidence = current
                    key = (a,b,kind)
                    spans[key] = max(spans.get(key,0.0),confidence)
            for i,((a,b),special,index) in enumerate(zip(chunk.offsets,chunk.special_tokens_mask,
                    logits[0].argmax(axis=-1),strict=True)):
                prefix,_,label=self.labels[int(index)].partition("-")
                kind=TYPES.get(label)
                if special or a==b or kind is None or prefix not in ("B","I"):
                    flush()
                    current=None
                    continue
                if not 0<=a<b<=len(text):
                    raise ValueError("Invalid offset")
                raw=logits[0,i].astype(np.float64)
                probs=np.exp(raw-raw.max())
                probs/=probs.sum()
                confidence=float(probs[self.ids_by_label[label]].sum())
                same=(current is not None and current[2]==kind
                      and (current[3]==label and prefix=="I" or kind=="PERSON"))
                if same and (a<=current[1] or text[current[1]:a].isspace()):
                    current=(current[0],max(b,current[1]),kind,label,min(current[4],confidence))
                else:
                    flush()
                    current=(a,b,kind,label,confidence)
            flush()
        return [(confidence,a,b,kind) for (a,b,kind),confidence in spans.items()]


def allowed(text,a,b,kind):
    value=text[a:b]
    if not any(c.isalnum() for c in value):
        return False
    if kind in NUMERIC | CONTEXTUAL:
        return any(c.isdigit() for c in value)
    if kind=="EMAIL":
        return "@" in value
    if kind=="IP":
        return any(c.isdigit() for c in value) and (":" in value or "." in value)
    return True


def supplement(text, original, patterns, proposals, config):
    mode,threshold=config
    out=list(original)
    if config==BASE:
        return out
    occupied=list(patterns)+out
    for score,a,b,kind in sorted(proposals,key=lambda x:(-x[0],x[1],x[2],x[3])):
        if score<threshold or kind not in GROUPS[mode] or not 0<=a<b<=len(text):
            continue
        if any(a<f.end and f.start<b for f in occupied) or not allowed(text,a,b,kind):
            continue
        f=Finding(a,b,kind,"local-electra-complement")
        out.append(f)
        occupied.append(f)
    return out


class Replay:
    name="local-electra-complement"
    def __init__(self,values):
        self.values=values
    def find(self,text):
        return self.values
    def classify_fields(self,paths):
        return {}


class Combined:
    name="local-electra-complement"
    def __init__(self,compact,electra,config):
        self.compact,self.electra,self.config=compact,electra,config
        self.rules=PatternResolver()
    def find(self,text):
        original=list(self.compact.find(text))
        if self.config==BASE:
            return original
        return supplement(text,original,list(self.rules.find(text)),
                          self.electra.proposals(text),self.config)
    def classify_fields(self,paths):
        return {}


def views(docs,compact,electra,rules):
    return [(list(compact.find(d["text"])),list(rules.find(d["text"])),
             electra.proposals(d["text"])) for d in docs]


def audit(docs,cache,config,rules,baseline=None):
    totals=Counter()
    masks=[]
    for i,(doc,(original,patterns,proposals)) in enumerate(zip(docs,cache,strict=True)):
        text=doc["text"]
        vault=TokenVault()
        output=SemanticTokenizer(vault,[rules,Replay(supplement(
            text,original,patterns,proposals,config))]).tokenize(text)
        row=redaction_metrics(doc,text,output,vault)
        totals.update({k:v for k,v in row.items() if type(v) is int})
        mask=row["_redaction_mask"]
        masks.append(mask)
        totals["changed_clean_documents"]+=int(not doc["sensitive"] and output!=text)
        if baseline is not None:
            gold=bytearray(len(text))
            for item in doc["sensitive"]:
                for m in re.finditer(re.escape(item["value"]),text):
                    a,b=m.span()
                    gold[a:b]=bytes([1])*(b-a)
            for g,old,new,ch in zip(gold,baseline[i],mask,text,strict=True):
                if ch.isspace():
                    continue
                totals["lost_gold"]+=int(bool(g and old and not new))
                totals["added_gold"]+=int(bool(g and new and not old))
                totals["added_ordinary"]+=int(bool(not g and new and not old))
    m=dict(totals)
    n=m.get("added_gold",0)+m.get("added_ordinary",0)
    m["incremental_precision"]=m.get("added_gold",0)/n if n else 1.0
    return m,masks


def eligible(m,b):
    return (m.get("lost_gold",0)==0 and m["official_hidden"]>=b["official_hidden"]
            and m["fully_hidden_values"]>=b["fully_hidden_values"]
            and m["incremental_precision"]>=.85
            and m["changed_clean_documents"]<=b["changed_clean_documents"])


def main():
    p=argparse.ArgumentParser()
    p.add_argument("compact",type=Path)
    p.add_argument("electra",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    docs=load("abcd")
    exclude={r[0] for r in REFERENCE}
    train=[d for i,d in enumerate(docs[:320]) if i%100 not in exclude]
    diag=[d for i,d in enumerate(docs[320:],320) if i%100 not in exclude]
    if len(docs)!=400 or len(train)!=288 or len(diag)!=72:
        raise ValueError("Corpus mismatch")
    socket.socket.connect=socket.socket.connect_ex=socket.create_connection=socket.getaddrinfo=block
    compact=LocalCompactNameResolver(a.compact,threads=2)
    electra=ElectraEvidence(a.electra)
    rules=PatternResolver()
    cache=views(train,compact,electra,rules)
    base,masks=audit(train,cache,BASE,rules)
    rows=[]
    for config in CONFIGS:
        row,_=audit(train,cache,config,rules,masks)
        ok=eligible(row,base)
        rows.append((config,row,ok))
        print(json.dumps({"cp203_train":list(config),"metrics":row,"eligible":ok}),flush=True)
    selected=min((r for r in rows if r[2]),key=lambda r:(
        -r[1]["fully_hidden_values"],-r[1]["official_hidden"],
        r[1]["extra_nonspace_chars"],r[1]["extra_values"],r[0]!=BASE))
    config=selected[0]
    del cache
    dc=views(diag,compact,electra,rules)
    db,dm=audit(diag,dc,BASE,rules)
    ds,_=audit(diag,dc,config,rules,dm)
    report={"cp203_selection":list(config),"train_base":base,"train_selected":selected[1],
            "diagnostic_base":db,"diagnostic_selected":ds,"diagnostic_gate":eligible(ds,db),
            "paired_excluded":40,"automatic_promotion":False}
    print(json.dumps(report),flush=True)
    a.out.write_text(json.dumps({"selection":report}),encoding="utf-8")
    if config==BASE or not eligible(ds,db):
        return
    reports=[]
    candidate=Combined(compact,electra,config)
    for scope,subset in (("paired-development",docs[3::10]),("all-development",docs)):
        row=evaluate(subset,candidate,scope,"compact-electra",rules=rules)
        row["config"]=list(config)
        reports.append(row)
        print(json.dumps(row),flush=True)
        a.out.write_text(json.dumps({"selection":report,"reports":reports}),encoding="utf-8")


if __name__=="__main__":
    main()
