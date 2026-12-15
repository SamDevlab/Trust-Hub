"""Frozen typed multilingual detector and corroborated generic-rule diagnostic.

No set E, reference tuning or production modifications. The name-only model
and typed model use one inference per document. A generic rule veto is purely
experimental and is never applied to typed default/strict findings.
"""
import argparse
import json
import re
import socket
import time
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

import exact_identifier_boundaries as boundaries
import multilingual_onnx_diagnostic as prior
from compact_segmentation_diagnostic import LOCAL_EXACT
from defensive_resolver_eval import block
from local_compact_names import REFERENCE, load
from overlap_email_integrity import evaluate_doc
from pt_br_address_birth import PortugueseAddressBirth
from trusthub.vault import PatternResolver
from trusthub.vault.local_onnx_names import LocalONNXNameResolver
from trusthub.vault.resolvers import Finding, GENERIC_KINDS

REV="4348999cd3c2e20c49615e9af7c6bbb45b64cd85"
SHA="139006aea2cbd8e709d322f056232570de54661f624143be4893aaa387190286"
TYPES={"GIVEN_NAME":"PERSON","SURNAME":"PERSON","COMPANY_NAME":"ORG",
       "ACCOUNT_NUMBER":"ACCOUNT","API_KEY":"SECRET","CREDIT_DEBIT_CARD":"CARD",
       "CUSTOMER_ID":"CUSTOMERID","CVV":"CARD","DATE_OF_BIRTH":"DOB",
       "DRIVERS_LICENSE":"GOVID","EMAIL":"EMAIL","EMPLOYEE_ID":"OTHERID",
       "GOVERNMENT_ID":"GOVID","IBAN":"IBAN","MAC_ADDRESS":"MAC",
       "MEDICAL_RECORD_NUMBER":"MRN","PASSPORT":"GOVID","PASSWORD":"SECRET",
       "PHONE":"PHONE","PIN":"SECRET","ROUTING_NUMBER":"ROUTING",
       "SSN":"SSN","STREET_ADDRESS":"ADDRESS","SECONDARY_ADDRESS":"ADDRESS",
       "TAX_ID":"TAXID"}
POLICIES=("gliner_strict","nym_names","nym_typed","gliner_nym_typed",
          "gliner_generic_corroborated")


class Nym(prior.Multilingual):
    name="lab-nym-int8"

    def __init__(self,root):
        paths=[root/n for n in ("config.json","tokenizer.json","model_int8.onnx")]
        self.hashes={p.name:prior.digest(p) for p in paths}
        assert self.hashes["model_int8.onnx"]==SHA
        config=json.loads(paths[0].read_text(encoding="utf-8"))
        self.labels={int(k):v for k,v in config["id2label"].items()}
        assert set(self.labels)==set(range(len(self.labels)))
        assert {"B-GIVEN_NAME","B-SURNAME","B-COMPANY_NAME"}<=set(self.labels.values())
        self.tokenizer=Tokenizer.from_file(str(paths[1]))
        self.tokenizer.no_padding()
        self.tokenizer.enable_truncation(max_length=512,stride=64)
        options=ort.SessionOptions()
        options.intra_op_num_threads=2
        options.inter_op_num_threads=1
        self.session=ort.InferenceSession(str(paths[2]),sess_options=options,
                                         providers=["CPUExecutionProvider"])
        self.inputs={i.name for i in self.session.get_inputs()}
        assert {"input_ids","attention_mask"}<=self.inputs<={
            "input_ids","attention_mask","token_type_ids"}
        assert [x.name for x in self.session.get_outputs()]==["logits"]

    def find(self,text):
        with patch.object(prior,"TYPES",TYPES):
            return super().find(text)


def generic_filter(strict,default,typed):
    # Preserve exact/default rules and all typed strict additions.
    protected=set(default)
    return [f for f in strict if f in protected or f.kind not in GENERIC_KINDS
            or any(f.start<t.end and t.start<f.end and
                   t.kind not in ("PERSON","ORG") for t in typed)]


def probes():
    g=Finding(2,8,"NUMBER","any-code")
    specific=Finding(2,8,"EMAIL","email")
    name=Finding(1,9,"PERSON","nym")
    code=Finding(2,8,"ACCOUNT","nym")
    assert generic_filter([g,specific],[specific],[])==[specific]
    assert generic_filter([g,specific],[specific],[name])==[specific]
    assert generic_filter([g,specific],[specific],[code])==[g,specific]
    assert generic_filter([g],[g],[])==[g]
    print("CP273-276 generic corroboration probes passed",flush=True)


def audit(docs,nym,gliner,localized=False):
    standard=PatternResolver()
    strict=PatternResolver(strict=True)
    local=PortugueseAddressBirth()
    totals={p:Counter() for p in POLICIES}
    elapsed={p:[] for p in POLICIES}
    attribution=Counter()
    for doc in docs:
        text=doc["text"]
        default=list(standard.find(text))
        rules=list(strict.find(text))
        if localized:
            local_spans=list(local.find(text))
            default+=local_spans
            rules+=local_spans
        t=time.perf_counter()
        typed=list(nym.find(text))
        nt=(time.perf_counter()-t)*1000
        t=time.perf_counter()
        g=list(gliner.find(text))
        gt=(time.perf_counter()-t)*1000
        names=[f for f in typed if f.kind in ("PERSON","ORG")]
        filtered=generic_filter(rules,default,typed)
        configs={
            "gliner_strict":(rules+g,gt),
            "nym_names":(rules+names,nt),
            "nym_typed":(rules+typed,nt),
            "gliner_nym_typed":(rules+g+typed,gt+nt),
            "gliner_generic_corroborated":(filtered+g,gt+nt),
        }
        gold={i for s in doc["sensitive"]
              for m in re.finditer(re.escape(s["value"]),text)
              for i in range(*m.span()) if not text[i].isspace()}
        baseline=None
        for p,(spans,inference) in configs.items():
            t=time.perf_counter()
            row=evaluate_doc(doc,spans,boundaries.exact_edges)
            elapsed[p].append(inference+(time.perf_counter()-t)*1000)
            m=row["_redaction_mask"]
            if baseline is None:
                baseline=m
            c=totals[p]
            c.update({k:v for k,v in row.items() if not k.startswith("_") and isinstance(v,int)})
            c["lost_sensitive_chars"]+=sum(bool(baseline[i] and not m[i]) for i in gold)
            c["gained_sensitive_chars"]+=sum(bool(m[i] and not baseline[i]) for i in gold)
            c["changed_clean"]+=int(not gold and any(m))
            for s in doc["sensitive"]:
                if s["kind"] not in ("PERSON","ORG"):
                    continue
                pos=[i for match in re.finditer(re.escape(s["value"]),text)
                     for i in range(*match.span()) if not text[i].isspace()]
                c["name_total"]+=1
                c["name_full"]+=int(bool(pos) and all(m[i] for i in pos))
        rejected=set(rules)-set(filtered)
        for f in rejected:
            attribution[f.kind+":removed_spans"]+=1
            attribution[f.kind+":removed_raw_gold_chars"]+=sum(i in gold for i in range(f.start,f.end))
    return {"policies":{p:{"metrics":totals[p],"mean_ms_including_scoring":sum(elapsed[p])/len(docs)}
                         for p in POLICIES},"generic_rule_attribution":attribution}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--nym",type=Path,required=True)
    p.add_argument("--gliner",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    probes()
    socket.socket.connect=socket.socket.connect_ex=socket.create_connection=socket.getaddrinfo=block
    n=Nym(a.nym)
    g=LocalONNXNameResolver(a.gliner,threads=2)
    docs=load("abcd")
    ex={r[0] for r in REFERENCE}
    abc=[d for i,d in enumerate(docs[:320]) if i%100 not in ex]
    d=[d for i,d in enumerate(docs[320:],320) if i%100 not in ex]
    pt=json.loads(Path("benchmarks/corpus/set_pt_br.json").read_text(encoding="utf-8"))
    assert len(abc)==288 and len(d)==72 and len(pt)==20
    report={"cp273_276":True,"revision":REV,"hashes":n.hashes,
            "diagnostic_only":True,"automatic_promotion":False,
            "abc":audit(abc,n,g),"d":audit(d,n,g)}
    with patch.object(boundaries,"EXACT",boundaries.EXACT|LOCAL_EXACT):
        report["pt_br"]=audit(pt,n,g,True)
    payload=json.dumps(report,sort_keys=True)
    print(payload,flush=True)
    a.out.write_text(payload,encoding="utf-8")


if __name__=="__main__":
    main()
