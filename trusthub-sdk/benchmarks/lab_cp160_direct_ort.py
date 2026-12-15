"""Experimental direct ONNX inference for the pinned uni-encoder span artifact.

GLiNER preprocessing/decoder semantics are based on its Apache-2.0 source:
https://github.com/urchade/GLiNER/tree/v0.2.30/gliner
Only support the qualified configuration, never silently adapt other models.
The runtime has no torch, transformers, or gliner dependency.
"""
import hashlib
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from trusthub.exceptions import VaultResolverError
from trusthub.vault.resolvers import Finding
from trusthub.vault.onnx_names import _windows

LABELS = ("person", "organization")
INPUTS = {"input_ids", "attention_mask", "words_mask", "text_lengths",
          "span_idx", "span_mask"}
WORDS = re.compile(r"\w+(?:[-_]\w+)*|\S")


class DirectEngine:
    def __init__(self, target, threads=2):
        self.config = json.loads((target/"gliner_config.json").read_text())
        c = self.config
        for key, value in (("words_splitter_type","whitespace"),
                           ("subtoken_pooling","first"),
                           ("logit_temperature",1.0),("logit_bias",0.0),
                           ("use_calibrator",False)):
            assert c.get(key,value)==value, key
        assert not c.get("precomputed_prompts_mode")
        assert not c.get("id_to_classes")
        self.width = int(c["max_width"])
        self.max_len = int(c["max_len"])
        self.tokenizer = Tokenizer.from_file(str(target/"tokenizer.json"))
        self.tokenizer.no_padding()
        self.tokenizer.no_truncation()
        self.ent = c.get("ent_token","<<ENT>>")
        self.sep = c.get("sep_token","<<SEP>>")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(str(target/"model.onnx"),
            sess_options=opts, providers=["CPUExecutionProvider"])
        assert {i.name for i in self.session.get_inputs()}==INPUTS
        assert [o.name for o in self.session.get_outputs()]==["logits"]

    def feed(self, text):
        matches = list(WORDS.finditer(text))
        n = len(matches)
        if n == 0:
            return matches,None
        if n > self.max_len:
            raise ValueError("Model word budget exceeded")
        prefix = [self.ent,LABELS[0],self.ent,LABELS[1],self.sep]
        encoded = self.tokenizer.encode(prefix+[m.group() for m in matches],
            is_pretokenized=True,add_special_tokens=True)
        if len(encoded.ids)>512:
            raise ValueError("Model subtoken budget exceeded")
        mask = []
        prev = None
        for wid in encoded.word_ids:
            mask.append(wid-len(prefix)+1 if wid is not None
                        and wid>=len(prefix) and wid!=prev else 0)
            prev = wid
        starts = np.repeat(np.arange(n,dtype=np.int64),self.width)
        ends = starts+np.tile(np.arange(self.width,dtype=np.int64),n)
        return matches, {
            "input_ids":np.asarray([encoded.ids],dtype=np.int64),
            "attention_mask":np.asarray([encoded.attention_mask],dtype=np.int64),
            "words_mask":np.asarray([mask],dtype=np.int64),
            "text_lengths":np.asarray([[n]],dtype=np.int64),
            "span_idx":np.stack((starts,ends),axis=1)[None,:,:],
            "span_mask":(ends<n)[None,:],
        }

    def predict_entities(self,text,labels,*,threshold):
        assert tuple(labels)==LABELS
        matches,feed = self.feed(text)
        if feed is None:
            return []
        n=len(matches)
        logits=self.session.run(["logits"],feed)[0]
        assert logits.shape==(1,n,self.width,2),logits.shape
        # For the fixed uncalibrated model, sigmoid is monotonic. Work on the
        # probability scale for threshold/greedy order parity with GLiNER.
        scores=1/(1+np.exp(-np.clip(logits[0],-80,80)))
        candidates=[]
        for a,w,c in np.argwhere(scores>threshold):
            a,w,c=map(int,(a,w,c))
            b=a+w
            if b<n:
                candidates.append((float(scores[a,w,c]),a,b,c))
        selected=[]
        for score,a,b,c in sorted(candidates,key=lambda row:-row[0]):
            if any(a<=y and x<=b for x,y,_ in selected):
                continue
            selected.append((a,b,c))
        return [{"start":matches[a].start(),"end":matches[b].end(),
                 "label":LABELS[c],"text":text[matches[a].start():matches[b].end()]}
                for a,b,c in sorted(selected)]


class DirectResolver:
    name="lab-direct-ort"

    def __init__(self,target,threads=2):
        self.engine=DirectEngine(target,threads)

    def find(self,text):
        found=set()
        try:
            for offset,part in _windows(text):
                for entity in self.engine.predict_entities(part,LABELS,threshold=0.4):
                    kind={"person":"PERSON","organization":"ORG"}[entity["label"]]
                    found.add((offset+entity["start"],offset+entity["end"],kind))
        except Exception:
            raise VaultResolverError("Direct ONNX detection failed") from None
        return [Finding(a,b,k,self.name) for a,b,k in sorted(found)]

    def classify_fields(self,paths):
        return {}


def input_digest(feed):
    h=hashlib.sha256()
    for name,value in sorted(feed.items()):
        h.update(name.encode())
        h.update(str(value.dtype).encode())
        h.update(str(value.shape).encode())
        h.update(value.tobytes())
    return h.hexdigest()
