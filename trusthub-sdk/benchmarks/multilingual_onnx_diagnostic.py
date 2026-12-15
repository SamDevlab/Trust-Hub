"""CP274: frozen local multilingual DistilBERT PERSON/ORG diagnostic.

No training, threshold search, set E, or fixed reference use. All reports
are aggregate and do not establish independent qualification.
"""
import argparse
import hashlib
import json
import socket
import time
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

import exact_identifier_boundaries as boundaries
from compact_segmentation_diagnostic import LOCAL_EXACT
from defensive_resolver_eval import block
from local_compact_names import REFERENCE, load
from overlap_email_integrity import evaluate_doc
from pt_br_address_birth import PortugueseAddressBirth
from trusthub.vault import PatternResolver
from trusthub.vault.local_onnx_names import LocalONNXNameResolver
from trusthub.vault.resolvers import Finding

REVISION="cc290600797dac78051ecebd561a769852999d67"
WEIGHT_SHA="1ebc91177ced827a31d5cc4fd8c461a2f1a39dda450e33b2e37467056c3f02e5"
TYPES={"PER":"PERSON","PERSON":"PERSON","ORG":"ORG","ORGANIZATION":"ORG"}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def decode(text, offsets, specials, indices, labels):
    output=[]
    active=None
    def flush():
        if active is not None:
            output.append(active)
    for (a,b),special,index in zip(offsets,specials,indices,strict=True):
        if special or a==b:
            flush()
            active=None
            continue
        if not 0<=a<b<=len(text):
            raise ValueError("Invalid token offsets")
        prefix,_,name=labels[int(index)].upper().partition("-")
        kind=TYPES.get(name)
        if prefix not in ("B","I") or kind is None:
            flush()
            active=None
            continue
        if active and active[2]==kind and (a<=active[1] or
                (prefix=="I" and text[active[1]:a].isspace())):
            active=(active[0],max(b,active[1]),kind)
        else:
            flush()
            active=(a,b,kind)
    flush()
    return output


def probes():
    text="Érica Silva, João."
    labels={0:"O",1:"B-PER",2:"I-PER",3:"B-ORG"}
    spans=decode(text,[(0,5),(6,11),(11,12),(13,17)], [0,0,0,0],
                 [1,2,0,1],labels)
    assert spans==[(0,11,"PERSON"),(13,17,"PERSON")]
    assert decode("A B",[(0,1),(2,3)],[0,0],[1,1],labels)==[
        (0,1,"PERSON"),(2,3,"PERSON")]
    assert not decode("A",[(0,1)],[1],[1],labels)
    print("CP274 decoder probes passed",flush=True)


class Multilingual:
    name="lab-yalen-multilingual"

    def __init__(self,root):
        paths=[root/n for n in ("config.json","tokenizer.json","model_quantized.onnx")]
        self.hashes={p.name:digest(p) for p in paths}
        if self.hashes["model_quantized.onnx"]!=WEIGHT_SHA:
            raise ValueError("Pinned model SHA256 mismatch")
        config=json.loads(paths[0].read_text(encoding="utf-8"))
        self.labels={int(k):v for k,v in config["id2label"].items()}
        assert set(self.labels)==set(range(len(self.labels)))
        assert {"B-PER","B-ORG"}<=set(self.labels.values())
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
        first=self.tokenizer.encode(text)
        found=set()
        for enc in (first,*first.overflowing):
            feed={"input_ids":np.asarray([enc.ids],dtype=np.int64),
                  "attention_mask":np.asarray([enc.attention_mask],dtype=np.int64),
                  "token_type_ids":np.asarray([enc.type_ids],dtype=np.int64)}
            logits=self.session.run(["logits"],{k:feed[k] for k in self.inputs})[0]
            if logits.shape!=(1,len(enc.ids),len(self.labels)) or not np.isfinite(logits).all():
                raise ValueError("Invalid model logits")
            found.update(decode(text,enc.offsets,enc.special_tokens_mask,
                                logits[0].argmax(axis=-1),self.labels))
        return [Finding(a,b,k,self.name) for a,b,k in sorted(found)]

    def classify_fields(self,paths):
        return {}


def audit(docs,models,localized=False):
    strict=PatternResolver(strict=True)
    local=PortugueseAddressBirth()
    totals={name:Counter() for name in models}
    times={name:[] for name in models}
    for doc in docs:
        text=doc["text"]
        rules=list(strict.find(text))
        if localized:
            rules+=list(local.find(text))
        for name,model in models.items():
            start=time.perf_counter()
            findings=list(model.find(text))
            row=evaluate_doc(doc,rules+findings,boundaries.exact_edges)
            times[name].append((time.perf_counter()-start)*1000)
            totals[name].update({k:v for k,v in row.items() if
                                 not k.startswith("_") and isinstance(v,int)})
            totals[name]["changed_clean"]+=int(not doc["sensitive"] and
                                              any(row["_redaction_mask"]))
    return {n:{"documents":len(docs),"metrics":v,"mean_ms_including_scoring":sum(times[n])/len(docs)}
            for n,v in totals.items()}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--yalen",type=Path,required=True)
    p.add_argument("--gliner",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    probes()
    socket.socket.connect=socket.socket.connect_ex=socket.create_connection=socket.getaddrinfo=block
    new=Multilingual(a.yalen)
    gliner=LocalONNXNameResolver(a.gliner,threads=2)
    docs=load("abcd")
    ex={r[0] for r in REFERENCE}
    abc=[d for i,d in enumerate(docs[:320]) if i%100 not in ex]
    d=[d for i,d in enumerate(docs[320:],320) if i%100 not in ex]
    pt=json.loads(Path("benchmarks/corpus/set_pt_br.json").read_text(encoding="utf-8"))
    assert len(abc)==288 and len(d)==72 and len(pt)==20
    models={"gliner":gliner,"yalen":new}
    report={"cp274":True,"revision":REVISION,"hashes":new.hashes,
            "diagnostic_only":True,"automatic_promotion":False,
            "abc":audit(abc,models),"d":audit(d,models)}
    with patch.object(boundaries,"EXACT",boundaries.EXACT|LOCAL_EXACT):
        report["pt_br"]=audit(pt,models,True)
    payload=json.dumps(report,sort_keys=True)
    print(payload,flush=True)
    a.out.write_text(payload,encoding="utf-8")


if __name__=="__main__":
    main()
