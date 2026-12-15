"""CP198: context-gated supplementary PII rules.

Development selection excludes the 40 fixed reference documents. Rules
are drawn from the SDK's existing pattern families. No attack-specific
logic, no corpus labels or reference values at inference time.
"""
import argparse
import json
import re
import socket
from collections import Counter
from pathlib import Path

from defensive_resolver_eval import evaluate, block
from lab_defensive_metrics import redaction_metrics
from local_compact_names import REFERENCE, load
from trusthub.vault import PatternResolver, SemanticTokenizer, TokenVault
from trusthub.vault import resolvers as r
from trusthub.vault.local_compact_names import LocalCompactNameResolver
from trusthub.vault.local_onnx_names import LocalONNXNameResolver

# Generic semantic fields, not corpus-specific values.
CONTEXT = {
    "identifier": re.compile(
        r"\b(?:account|passport|tax|social security|ssn|employee|customer|member|"
        r"patient|medical record|policy|claim|case|license|routing|iban|swift|"
        r"badge|credential|registration|reference id|identifier)\b", re.I),
    "birth": re.compile(r"\b(?:born|date of birth|birth date|birthday|dob)\b", re.I),
    "card": re.compile(r"\b(?:cvv2?|cvc2?|security code|expiry|expiration|expires|pin)\b", re.I),
}
CONFIGS = (
    (),
    ("identifier",),
    ("birth",),
    ("card",),
    ("identifier","birth"),
    ("identifier","card"),
    ("birth","card"),
    ("identifier","birth","card"),
)
FAMILIES = {
    "identifier": tuple(p for p in r.STRICT_PATTERNS if p.kind=="NUMBER"),
    "birth": tuple(p for p in r.STRICT_PATTERNS if p.kind=="DATE"),
    "card": r._CARD_DETAILS,
}


class SelectiveRules:
    name="patterns"
    def __init__(self, config):
        self.config=config
        self.base=PatternResolver()
        self.extra={k:PatternResolver(FAMILIES[k]) for k in config}

    def find(self,text):
        yield from self.base.find(text)
        for family,rule in self.extra.items():
            for f in rule.find(text):
                # Limit context to the same field / clause, before the value.
                preceding=text[max(0,f.start-60):f.start]
                preceding=re.split(r"[\n;!?]",preceding)[-1]
                if CONTEXT[family].search(preceding):
                    yield f

    def classify_fields(self,paths):
        return {}


class Replay:
    name="local-replay"
    def __init__(self,spans):
        self.spans=spans
    def find(self,text):
        return self.spans
    def classify_fields(self,paths):
        return {}


def audit(docs,cache,config,baseline=None):
    rules=SelectiveRules(config)
    total=Counter()
    masks=[]
    for i,(doc,spans) in enumerate(zip(docs,cache,strict=True)):
        text=doc["text"]
        vault=TokenVault()
        output=SemanticTokenizer(vault,[rules,Replay(spans)]).tokenize(text)
        m=redaction_metrics(doc,text,output,vault)
        total.update({k:v for k,v in m.items() if type(v) is int})
        mask=m["_redaction_mask"]
        masks.append(mask)
        total["changed_clean_documents"]+=int(not doc["sensitive"] and output!=text)
        if baseline is not None:
            gold=bytearray(len(text))
            for item in doc["sensitive"]:
                for match in re.finditer(re.escape(item["value"]),text):
                    a,b=match.span()
                    gold[a:b]=bytes([1])*(b-a)
            for g,old,new,ch in zip(gold,baseline[i],mask,text,strict=True):
                if ch.isspace():
                    continue
                total["lost_gold"]+=int(bool(g and old and not new))
                total["added_gold"]+=int(bool(g and new and not old))
                total["added_ordinary"]+=int(bool(not g and new and not old))
    result=dict(total)
    added=result.get("added_gold",0)+result.get("added_ordinary",0)
    result["incremental_precision"]=result.get("added_gold",0)/added if added else 1.0
    return result,masks


def eligible(m,b):
    return (m.get("lost_gold",0)==0
            and m["official_hidden"]>=b["official_hidden"]
            and m["fully_hidden_values"]>=b["fully_hidden_values"]
            and m["incremental_precision"]>=.85
            and m["changed_clean_documents"]<=b["changed_clean_documents"])


def main():
    p=argparse.ArgumentParser()
    p.add_argument("artifact",type=Path)
    p.add_argument("--model",choices=("compact","gliner"),required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    docs=load("abcd")
    exclude={r[0] for r in REFERENCE}
    train=[d for i,d in enumerate(docs[:320]) if i%100 not in exclude]
    diag=[d for i,d in enumerate(docs[320:],320) if i%100 not in exclude]
    if len(docs)!=400 or len(train)!=288 or len(diag)!=72:
        raise ValueError("Corpus mismatch")
    socket.socket.connect=socket.socket.connect_ex=socket.create_connection=socket.getaddrinfo=block
    resolver=(LocalCompactNameResolver if a.model=="compact" else LocalONNXNameResolver)(a.artifact,threads=2)
    cache=[list(resolver.find(d["text"])) for d in train]
    base,masks=audit(train,cache,())
    rows=[]
    for config in CONFIGS:
        row,_=audit(train,cache,config,masks)
        ok=eligible(row,base)
        rows.append((config,row,ok))
        print(json.dumps({"cp198_train":list(config),"model":a.model,"metrics":row,"eligible":ok}),flush=True)
    selected=min((r for r in rows if r[2]),key=lambda r:(
        -r[1]["fully_hidden_values"],-r[1]["official_hidden"],
        r[1]["extra_nonspace_chars"],r[1]["extra_values"],len(r[0])))
    config=selected[0]
    del cache
    cache=[list(resolver.find(d["text"])) for d in diag]
    db,dm=audit(diag,cache,())
    ds,_=audit(diag,cache,config,dm)
    report={"cp198_selection":list(config),"model":a.model,"train_base":base,
        "train_selected":selected[1],"diagnostic_base":db,"diagnostic_selected":ds,
        "diagnostic_gate":eligible(ds,db),"paired_excluded":40,"automatic_promotion":False}
    print(json.dumps(report),flush=True)
    if not config or not eligible(ds,db):
        a.out.write_text(json.dumps({"selection":report,"promising":False}),encoding="utf-8")
        return
    reports=[]
    for scope,subset in (("paired-development",docs[3::10]),("all-development",docs)):
        row=evaluate(subset,resolver,scope,a.model,rules=SelectiveRules(config))
        row["policy"]="selective"
        row["selected_families"]=list(config)
        reports.append(row)
        print(json.dumps(row),flush=True)
        a.out.write_text(json.dumps({"selection":report,"reports":reports}),encoding="utf-8")


if __name__=="__main__":
    main()
