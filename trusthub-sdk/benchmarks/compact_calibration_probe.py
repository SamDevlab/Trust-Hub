"""CP183: calibrate compact BERT token classification on A-C, check D.

The ONNX export is pinned; downloads are a separate preparation step.
No corpus data goes to a model service. No tuning on set E.
"""
import argparse
import hashlib
import json
import socket
import statistics
import time
from collections import Counter
from pathlib import Path

from trusthub.vault import AMOUNT_PATTERNS, DEFAULT_PATTERNS, PatternResolver, SemanticTokenizer, TokenVault
from trusthub.vault.resolvers import Finding
from trusthub.vault.local_onnx_names import _windows
from trusthub.vault.tokens import TOKEN
from local_onnx_names import coverage

REPO = "onnx-community/bert-small-pii-detection-ONNX"
REVISION = "6cb4e77c2b2c7f81e731b88cffa9b7a6fc675a4c"
MODELS = {"fp32":"onnx/model.onnx", "int8":"onnx/model_int8.onnx"}
KINDS = {"PERSON":"PERSON","ORGANIZATION":"ORG"}
BIAS_GRID = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0)
PINNED = {"config.json":"0e4a9201c26b524b3b406dce8b2e1ccc178680775f9c579c351af1d9e3cc0ed7","tokenizer.json":"d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66","README.md":"85be6b2101aee75e07645704358d977bb4c7e6b539fab7583d99df88bf8193b5","onnx/model.onnx":"f730a12d6220f101ed0766235790a014aaf30e61c8879e6ccf6f82a6302b60e6","onnx/model_int8.onnx":"40e94266f077c088d3dda3e12fe7be8faa1cae862c3e3fe84b799439c509095a"}


def blocked(*args, **kwargs):
    raise RuntimeError("Network disabled during inference")


def prepare(root):
    from huggingface_hub import snapshot_download
    snapshot_download(REPO, revision=REVISION, token=False, local_dir=root,
        allow_patterns=["config.json","tokenizer.json","README.md",*MODELS.values()])
    files = {}
    for name in ("config.json","tokenizer.json","README.md",*MODELS.values()):
        with (root/name).open("rb") as f:
            files[name]=hashlib.file_digest(f,"sha256").hexdigest()
    (root/"manifest.json").write_text(json.dumps(files),encoding="utf-8")
    print(json.dumps({"revision":REVISION,"downloaded_sha256":files}),flush=True)


def verify(root):
    manifest=json.loads((root/"manifest.json").read_text(encoding="utf-8"))
    if manifest != PINNED:
        raise ValueError("Unexpected manifest")
    for name,expected in manifest.items():
        with (root/name).open("rb") as f:
            if hashlib.file_digest(f,"sha256").hexdigest()!=expected:
                raise ValueError("Artifact digest mismatch")


class Compact:
    name="lab-compact-bert"

    def __init__(self,root,variant,threads):
        self.bias = (0.0, 0.0)
        import onnxruntime as ort
        from tokenizers import Tokenizer
        verify(root)
        c=json.loads((root/"config.json").read_text(encoding="utf-8"))
        self.labels={int(k):v for k,v in c["id2label"].items()}
        if not {"B-PERSON","I-PERSON","B-ORGANIZATION","I-ORGANIZATION","O"}<=set(self.labels.values()):
            raise ValueError("Unexpected label schema")
        self.limit=min(512,int(c["max_position_embeddings"]))
        self.tok=Tokenizer.from_file(str(root/"tokenizer.json"))
        self.tok.no_truncation()
        self.tok.no_padding()
        opts=ort.SessionOptions()
        opts.intra_op_num_threads=threads
        opts.inter_op_num_threads=1
        opts.graph_optimization_level=ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess=ort.InferenceSession(str(root/MODELS[variant]),sess_options=opts,providers=["CPUExecutionProvider"])
        self.inputs={x.name for x in self.sess.get_inputs()}
        if not ({"input_ids","attention_mask"}<=self.inputs<={"input_ids","attention_mask","token_type_ids"}):
            raise ValueError("Unexpected model inputs")

    def find(self,text):
        import numpy as np
        spans=set()
        for offset,chunk in _windows(text):
            enc=self.tok.encode(chunk,add_special_tokens=True)
            if len(enc.ids)>self.limit:
                raise ValueError("Token budget exceeded")
            values={"input_ids":enc.ids,"attention_mask":enc.attention_mask,"token_type_ids":enc.type_ids}
            feed={k:np.array([values[k]],dtype=np.int64) for k in self.inputs}
            logits=self.sess.run(["logits"],feed)[0]
            if logits.shape!=(1,len(enc.ids),len(self.labels)) or not np.isfinite(logits).all():
                raise ValueError("Invalid logits")
            adjusted = logits[0].copy()
            for idx, label in self.labels.items():
                kind = label.partition("-")[2]
                if kind in KINDS:
                    adjusted[:,idx] += self.bias[0 if kind=="PERSON" else 1]
            current=None
            for (a,b),special,label_id in zip(enc.offsets,enc.special_tokens_mask,adjusted.argmax(axis=-1),strict=True):
                label=self.labels[int(label_id)]
                prefix,_,kind=label.partition("-")
                if special or a==b or kind not in KINDS:
                    if current:
                        spans.add(current)
                        current=None
                    continue
                if not 0<=a<b<=len(chunk):
                    raise ValueError("Invalid offset")
                a,b=a+offset,b+offset
                k=KINDS[kind]
                if current and current[2]==k and prefix=="I" and (a<=current[1] or text[current[1]:a].isspace()):
                    current=(current[0],max(b,current[1]),k)
                else:
                    if current:
                        spans.add(current)
                    current=(a,b,k)
            if current:
                spans.add(current)
        return [Finding(a,b,k,self.name) for a,b,k in sorted(spans)]

    def classify_fields(self,paths):
        return {}


def evaluate(detector, rules, docs, bias):
    detector.bias = bias
    times=[]
    totals=Counter()
    for doc in docs:
        vault=TokenVault()
        start=time.perf_counter()
        output=SemanticTokenizer(vault,[rules,detector]).tokenize(doc["text"])
        times.append((time.perf_counter()-start)*1000)
        row=coverage(doc,output,vault)
        visible=TOKEN.sub(" ",output)
        labels=[x["value"] for x in doc["sensitive"]]
        row["legacy_hidden"]=sum(x["value"] not in visible for x in doc["sensitive"]
                                  if x["kind"] in ("PERSON","ORG"))
        row["extra_values"]=sum(not any(v in x or x in v for x in labels) for _,v in vault.known_values())
        totals.update(row)
    return {"bias":list(bias),"documents":len(docs),"mean_ms":statistics.mean(times),
            "p95_ms":statistics.quantiles(times,n=100)[94],"metrics":dict(totals)}


def qualify(root,variant,threads):
    socket.socket.connect=socket.socket.connect_ex=socket.create_connection=blocked
    detector=Compact(root,variant,threads)
    detector.find("A routine administrative message.")
    rules=PatternResolver(DEFAULT_PATTERNS+AMOUNT_PATTERNS,strict=True)
    def load(sets):
        return [d for s in sets for d in json.loads(
            Path(f"benchmarks/corpus/set_{s}.json").read_text(
                encoding="utf-8").replace("<join>",""))]
    train=load("abc")
    diagnostic=load("d")
    if len(train)!=320 or len(diagnostic)!=80:
        raise ValueError("Corpus mismatch")
    # Separate PERSON/ORG offsets on a bounded predeclared grid.
    grid=list(dict.fromkeys([(b,b) for b in BIAS_GRID]+
        [(b,0.0) for b in BIAS_GRID]+[(0.0,b) for b in BIAS_GRID]))
    results=[]
    for bias in grid:
        row=evaluate(detector,rules,train,bias)
        results.append(row)
        print(json.dumps({"compact_calibration_dev":variant,**row}),flush=True)
    # Select only on A-C; D is diagnostic, not independent.
    def rates(r):
        m=r["metrics"]
        return (m["names_fully_hidden"]/m["names_total"],
                m["legacy_hidden"]/m["names_total"])
    feasible=[r for r in results if min(rates(r))>=0.95]
    if feasible:
        selected=min(feasible,key=lambda r:(r["metrics"]["extra_values"],
            r["metrics"]["extra_nonspace_chars"],-rates(r)[0],sum(r["bias"])))
    else:
        selected=min(results,key=lambda r:(-rates(r)[0],-rates(r)[1],
            r["metrics"]["extra_values"],sum(r["bias"])))
    baseline=evaluate(detector,rules,diagnostic,(0.0,0.0))
    check=evaluate(detector,rules,diagnostic,tuple(selected["bias"]))
    print(json.dumps({"compact_calibration_complete":True,"variant":variant,
        "dev_selected":selected,"dev_target_met":bool(feasible),
        "diagnostic_baseline":baseline,"diagnostic_selected":check,
        "diagnostic_target_met":min(rates(check))>=0.95,
        "independent_validation":False,"automatic_promotion":False}),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=("prepare","evaluate"))
    p.add_argument("root",type=Path)
    p.add_argument("--variant",choices=tuple(MODELS),default="fp32")
    p.add_argument("--threads",type=int,choices=range(1,9),default=2)
    args=p.parse_args()
    if args.action=="prepare":
        prepare(args.root)
    else:
        qualify(args.root,args.variant,args.threads)
