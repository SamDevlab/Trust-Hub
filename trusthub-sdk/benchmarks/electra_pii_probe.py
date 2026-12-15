"""CP201: screen independent compact ELECTRA PII classifier.

Fixed public revision; no remote model code. Explicit prepare step downloads
only data files. Evaluation is local on synthetic A-D, never E. The artifact
manifest is an experimental reproducibility record, not a production trust root.
"""
import argparse
import hashlib
import json
import re
import socket
from pathlib import Path

from defensive_resolver_eval import evaluate, block
from local_compact_names import load
from trusthub.vault import AMOUNT_PATTERNS, DEFAULT_PATTERNS, PatternResolver
from trusthub.vault.resolvers import Finding

REPO="tinylens/pii-detection-small"
REVISION="7628024ea46af27f06306d947b8dedde3774b5a7"
FILES=("README.md","config.json","tokenizer.json","onnx/model_quantized.onnx")
PINNED={"README.md":"7a2c77b103f5c72d80730b5c345f13b3a0d836ea03b6e4e5e3d3d0d404befbbc",
        "config.json":"736bcbf16640ec6b8c951c4f9856b5fd0d8996d6fc25357cd195980acd7b6033",
        "tokenizer.json":"91f1def9b9391fdabe028cd3f3fcc4efd34e5d1f08c3bf2de513ebb5911a1854",
        "onnx/model_quantized.onnx":"3e79aae5b09261f3508a938e43792ea47d0826004fe4bd8a8ac4ed31dca38b66"}
NAMES={"first_name":"PERSON","last_name":"PERSON","company_name":"ORG"}
TYPES={**NAMES,"account_number":"ACCOUNT","api_key":"SECRET","bank_routing_number":"ROUTING",
       "certificate_license_number":"GOVID","credit_debit_card":"CARD","customer_id":"CUSTOMERID",
       "cvv":"CARDINFO","date_of_birth":"DOB","email":"EMAIL","employee_id":"OTHERID",
       "health_plan_beneficiary_number":"HEALTHID","ipv4":"IP","ipv6":"IP",
       "medical_record_number":"MRN","national_id":"GOVID","password":"SECRET",
       "phone_number":"PHONE","pin":"SECRET","ssn":"SSN","street_address":"ADDRESS",
       "swift_bic":"BIC","tax_id":"TAXID","unique_id":"OTHERID"}


def hashes(root):
    result={}
    for name in FILES:
        path=root/name
        if not path.is_file() or path.is_symlink():
            raise ValueError("Missing or linked model file")
        with path.open("rb") as stream:
            result[name]=hashlib.file_digest(stream,"sha256").hexdigest()
    if result != PINNED:
        raise ValueError('Unexpected artifact digest')
    return result


def prepare(root):
    from huggingface_hub import snapshot_download
    snapshot_download(REPO,revision=REVISION,local_dir=root,allow_patterns=list(FILES),token=False)
    readme=(root/"README.md").read_text(encoding="utf-8")
    if not re.search(r"^license:\s*apache-2\.0\s*$",readme,re.M):
        raise ValueError("Unexpected declared model license")
    report={"repository":REPO,"revision":REVISION,"license":"apache-2.0","hashes":hashes(root)}
    (root/"manifest.json").write_text(json.dumps(report),encoding="utf-8")
    print(json.dumps({"cp201_prepared":report}),flush=True)


class Electra:
    name="lab-electra"
    def __init__(self,root,mode):
        import onnxruntime as ort
        from tokenizers import Tokenizer
        manifest=json.loads((root/"manifest.json").read_text(encoding="utf-8"))
        if manifest!={"repository":REPO,"revision":REVISION,"license":"apache-2.0","hashes":hashes(root)}:
            raise ValueError("Artifact manifest mismatch")
        self.labels={int(k):v for k,v in json.loads((root/"config.json").read_text(encoding="utf-8"))["id2label"].items()}
        if len(self.labels)!=111 or set(self.labels)!=set(range(111)):
            raise ValueError("Unexpected label schema")
        if not {"B-first_name","B-last_name","B-company_name","O"}<=set(self.labels.values()):
            raise ValueError("Missing name labels")
        self.mapping=NAMES if mode=="names" else TYPES
        self.tok=Tokenizer.from_file(str(root/"tokenizer.json"))
        self.tok.no_padding()
        self.tok.enable_truncation(max_length=512,stride=128)
        opts=ort.SessionOptions()
        opts.intra_op_num_threads=2
        opts.inter_op_num_threads=1
        opts.use_deterministic_compute=True
        self.session=ort.InferenceSession(str(root/"onnx/model_quantized.onnx"),
            sess_options=opts,providers=["CPUExecutionProvider"])
        if {i.name for i in self.session.get_inputs()}!={"input_ids","attention_mask"}:
            raise ValueError("Unexpected ONNX input schema")
        if [o.name for o in self.session.get_outputs()]!=["logits"]:
            raise ValueError("Unexpected ONNX output schema")

    def find(self,text):
        import numpy as np
        spans=set()
        enc=self.tok.encode(text)
        for chunk in (enc,*enc.overflowing):
            feed={"input_ids":np.asarray([chunk.ids],dtype=np.int64),
                  "attention_mask":np.asarray([chunk.attention_mask],dtype=np.int64)}
            logits=self.session.run(["logits"],feed)[0]
            if logits.shape!=(1,len(chunk.ids),111) or not np.isfinite(logits).all():
                raise ValueError("Invalid logits")
            current=None
            def flush():
                if current is not None:
                    spans.add(current[:3])
            for (a,b),special,index in zip(chunk.offsets,chunk.special_tokens_mask,
                    logits[0].argmax(axis=-1),strict=True):
                prefix,_,label=self.labels[int(index)].partition("-")
                kind=self.mapping.get(label)
                if special or a==b or kind is None or prefix not in ("B","I"):
                    flush()
                    current=None
                    continue
                if not 0<=a<b<=len(text):
                    raise ValueError("Invalid tokenizer offset")
                same=(current is not None and current[2]==kind
                      and (current[3]==label and prefix=="I" or kind=="PERSON"))
                if same and (a<=current[1] or text[current[1]:a].isspace()):
                    current=(current[0],max(b,current[1]),kind,label)
                else:
                    flush()
                    current=(a,b,kind,label)
            flush()
        return [Finding(a,b,k,self.name) for a,b,k in sorted(spans)]

    def classify_fields(self,paths):
        return {}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=("prepare","evaluate"))
    p.add_argument("root",type=Path)
    p.add_argument("--out",type=Path)
    args=p.parse_args()
    if args.action=="prepare":
        prepare(args.root)
        return
    socket.socket.connect=socket.socket.connect_ex=socket.create_connection=socket.getaddrinfo=block
    docs=load("abcd")
    if len(docs)!=400:
        raise ValueError("Development corpus mismatch")
    reports=[]
    for mode in ("names","typed"):
        resolver=Electra(args.root,mode)
        rules=PatternResolver(DEFAULT_PATTERNS+AMOUNT_PATTERNS,strict=True) if mode=="names" else PatternResolver()
        # These are fixed baseline experiments, not threshold selection.
        for scope,subset in (("paired-development",docs[3::10]),("all-development",docs)):
            report=evaluate(subset,resolver,scope,"electra-"+mode,rules=rules)
            report["policy"]="strict-amount" if mode=="names" else "default"
            reports.append(report)
            print(json.dumps(report),flush=True)
            args.out.write_text(json.dumps(reports),encoding="utf-8")


if __name__=="__main__":
    main()
