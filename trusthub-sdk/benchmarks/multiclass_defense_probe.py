"""CP195: evaluate other PII classes from the existing local token classifier.

Name decoding is frozen. Only use semantically specific labels and
calibrate the added typed spans on A-C, excluding the paired Qwen sample.
Ambiguous dates/locations require explicit contextual evidence. This is
research on invented data, not an enabled SDK resolver.
"""
import argparse
import json
import re
import socket
from collections import Counter
from pathlib import Path

import numpy as np

from defensive_resolver_eval import evaluate, block
from lab_defensive_metrics import redaction_metrics
from local_compact_names import REFERENCE, load
from trusthub.vault import PatternResolver, SemanticTokenizer, TokenVault
from trusthub.vault import local_compact_names as compact
from trusthub.vault.resolvers import Finding, KINDS

SPECIFIC = {
    "EMAIL_ADDRESS":"EMAIL","CREDIT_CARD":"CARD","PHONE_NUMBER":"PHONE",
    "IBAN_CODE":"IBAN","IP_ADDRESS":"IP","PASSWORD":"SECRET",
    "US_SSN":"SSN","US_BANK_NUMBER":"ACCOUNT","US_PASSPORT":"GOVID",
    "US_ITIN":"TAXID","US_DRIVER_LICENSE":"GOVID","US_LICENSE_PLATE":"OTHERID",
    "IMEI":"OTHERID","MAC_ADDRESS":"OTHERID",
}
# Ambiguous categories must not be treated as private solely by their label.
CONTEXTUAL = {"LOCATION":"ADDRESS","DATE_TIME":"DOB"}
BASE=("names",1.0)
CONFIGS=(BASE,("specific",.95),("specific",.80),("specific",.60),
         ("contextual",.95),("contextual",.80),("contextual",.60))
BIRTH=re.compile(r"\b(?:date of birth|birth date|birthday|born|dob)\b",re.I)
STREET=re.compile(r"\b(?:street|st|road|rd|avenue|ave|lane|ln|drive|dr|boulevard|blvd|way|court|ct)\b",re.I)


def view(engine,text):
    chunks=[]
    for offset,chunk in compact._windows(text):
        enc=engine.tok.encode(chunk,add_special_tokens=True)
        if len(enc.ids)>engine.limit:
            raise ValueError("Token budget exceeded")
        values={"input_ids":enc.ids,"attention_mask":enc.attention_mask,
                "token_type_ids":enc.type_ids}
        feed={key:np.array([values[key]],dtype=np.int64) for key in engine.inputs}
        logits=engine.sess.run(["logits"],feed)[0]
        if logits.shape!=(1,len(enc.ids),len(engine.labels)) or not np.isfinite(logits).all():
            raise ValueError("Invalid model output")
        rows=[]
        typed=[]
        for i,((a,b),special,wid) in enumerate(zip(
                enc.offsets,enc.special_tokens_mask,enc.word_ids,strict=True)):
            if special or a==b:
                continue
            if not 0<=a<b<=len(chunk):
                raise ValueError("Invalid offset")
            raw=logits[0,i]
            e=np.array([max(raw[engine.other]),*raw[engine.ids]],dtype=np.float64)
            rows.append((offset+a,offset+b,wid,e))
            winner=int(raw.argmax())
            prefix,_,label=engine.labels[winner].partition("-")
            probs=np.exp(raw.astype(np.float64)-float(raw.max()))
            probs/=probs.sum()
            indices=[j for j,v in engine.labels.items() if v.partition("-")[2]==label]
            conf=float(probs[indices].sum())
            typed.append((offset+a,offset+b,prefix,label,conf))
        if rows:
            chunks.append((rows,typed))
    return chunks


def allow(text,a,b,label,mode):
    value=text[a:b]
    if not any(ch.isalnum() for ch in value):
        return False
    if label=="DATE_TIME":
        return mode=="contextual" and bool(BIRTH.search(text[max(0,a-50):a]))
    if label=="LOCATION":
        return mode=="contextual" and any(ch.isdigit() for ch in value) and bool(STREET.search(value))
    if label=="EMAIL_ADDRESS":
        return "@" in value
    if label in {"US_SSN","US_BANK_NUMBER","US_ITIN","CREDIT_CARD","PHONE_NUMBER",
                 "IBAN_CODE","IMEI","IP_ADDRESS","US_PASSPORT","US_DRIVER_LICENSE",
                 "US_LICENSE_PLATE","MAC_ADDRESS"}:
        return any(ch.isdigit() for ch in value)
    return True


def decode(text,chunks,config):
    mode,threshold=config
    spans=set()
    allowed=SPECIFIC if mode!="contextual" else {**SPECIFIC,**CONTEXTUAL}
    for rows,typed in chunks:
        spans.update(compact.consensus(text,rows,compact.CONFIG))
        if mode=="names":
            continue
        current=None
        def flush(entry):
            if entry is None:
                return
            a,b,label,scores=entry
            if sum(scores)/len(scores)>=threshold and allow(text,a,b,label,mode):
                kind=allowed[label]
                if kind not in KINDS:
                    raise ValueError("Unsupported SDK type")
                spans.add((a,b,kind))
        for a,b,prefix,label,confidence in typed:
            if label not in allowed or prefix not in ("B","I"):
                flush(current)
                current=None
            elif (current is not None and prefix=="I" and label==current[2]
                  and (a<=current[1] or text[current[1]:a].isspace())):
                current=(current[0],max(b,current[1]),label,current[3]+[confidence])
            else:
                flush(current)
                current=(a,b,label,[confidence])
        flush(current)
    return [Finding(a,b,k,"lab-multiclass-defense") for a,b,k in sorted(spans)]


class Replay:
    name="lab-multiclass-defense"
    def __init__(self,spans):
        self.spans=spans
    def find(self,text):
        return self.spans
    def classify_fields(self,paths):
        return {}


class Typed:
    name="lab-multiclass-defense"
    def __init__(self,resolver,config):
        self.resolver=resolver
        self.config=config
    def find(self,text):
        if self.config==BASE:
            return self.resolver.find(text)
        with self.resolver._lock:
            return decode(text,view(self.resolver._engine,text),self.config)
    def classify_fields(self,paths):
        return {}


def audit(docs,cache,config,baseline=None):
    rules=PatternResolver()
    totals=Counter()
    masks=[]
    for i,doc in enumerate(docs):
        text=doc["text"]
        vault=TokenVault()
        output=SemanticTokenizer(vault,[rules,Replay(decode(text,cache[i],config))]).tokenize(text)
        row=redaction_metrics(doc,text,output,vault)
        totals.update({k:v for k,v in row.items() if type(v) is int})
        mask=row["_redaction_mask"]
        masks.append(mask)
        if baseline is not None:
            gold=bytearray(len(text))
            for item in doc["sensitive"]:
                for match in re.finditer(re.escape(item["value"]),text):
                    a,b=match.span()
                    gold[a:b]=bytes([1])*(b-a)
            for g,old,new,ch in zip(gold,baseline[i],mask,text,strict=True):
                if ch.isspace():
                    continue
                totals["lost_gold"]+=int(bool(g and old and not new))
                totals["new_gold"]+=int(bool(g and new and not old))
                totals["new_ordinary"]+=int(bool(not g and new and not old))
    report=dict(totals)
    new=report.get("new_gold",0)+report.get("new_ordinary",0)
    report["added_character_precision"]=report.get("new_gold",0)/new if new else 1.0
    return report,masks


def qualifies(row,base):
    return (row.get("lost_gold",0)==0
            and row["official_hidden"]>=base["official_hidden"]
            and row["fully_hidden_values"]>=base["fully_hidden_values"]
            and row["added_character_precision"]>=.85)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    docs=load("abcd")
    exclude={r[0] for r in REFERENCE}
    train=[d for i,d in enumerate(docs[:320]) if i%100 not in exclude]
    diagnostic=[d for i,d in enumerate(docs[320:],320) if i%100 not in exclude]
    if len(docs)!=400 or len(train)!=288 or len(diagnostic)!=72:
        raise ValueError("Corpus mismatch")
    socket.socket.connect=socket.socket.connect_ex=socket.create_connection=socket.getaddrinfo=block
    resolver=compact.LocalCompactNameResolver(args.root,threads=2)
    cache=[view(resolver._engine,d["text"]) for d in train]
    base,masks=audit(train,cache,BASE)
    rows=[]
    for cfg in CONFIGS:
        row,_=audit(train,cache,cfg,masks)
        eligible=qualifies(row,base)
        rows.append((cfg,row,eligible))
        print(json.dumps({"cp195_development":list(cfg),"metrics":row,"eligible":eligible}),flush=True)
    selected=min((r for r in rows if r[2]),key=lambda r:(
        -r[1]["fully_hidden_values"],-r[1]["official_hidden"],
        r[1]["extra_nonspace_chars"],r[1]["extra_values"],r[0]!=BASE))
    config=selected[0]
    del cache
    dcache=[view(resolver._engine,d["text"]) for d in diagnostic]
    db,dm=audit(diagnostic,dcache,BASE)
    ds,_=audit(diagnostic,dcache,config,dm)
    print(json.dumps({"cp195_selection":list(config),"train_base":base,
        "train_selected":selected[1],"diagnostic_base":db,"diagnostic_selected":ds,
        "diagnostic_gate":qualifies(ds,db),"paired_documents_excluded":40,
        "automatic_promotion":False}),flush=True)
    candidate=Typed(resolver,config)
    # CP193 uses the same published test cases, not new attack constructions.
    results=[]
    for scope,subset in (("all-development",docs),("paired-development",docs[3::10])):
        row=evaluate(subset,candidate,scope,"multiclass-compact")
        row["config"]=list(config)
        results.append(row)
        print(json.dumps(row),flush=True)
    args.out.write_text(json.dumps(results),encoding="utf-8")


if __name__=="__main__":
    main()
