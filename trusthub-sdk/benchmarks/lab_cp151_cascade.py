"""Cascade experiment inspired by candidate-window research.

Only A-C for configuration selection, D for development validation. No E.
No name lists, no cached document predictions, no external inference.
"""
import json
import os
import re
import socket
from collections import Counter
from pathlib import Path

import spacy
import torch
from trusthub.vault.onnx_names import ONNXNameResolver
from trusthub.vault.resolvers import Finding
from lab_cp147_gliner import evaluate
from lab_cp147_metric_audit import selftest
from lab_cp150_onnx_runtime import block_network


def windows(text, spans, radius):
    intervals = []
    for a,b in spans:
        start,end = max(0,a-radius),min(len(text),b+radius)
        while start > 0 and not text[start-1].isspace():
            start -= 1
        while end < len(text) and not text[end].isspace():
            end += 1
        intervals.append((start,end))
    result = []
    for a,b in sorted(intervals):
        if result and a <= result[-1][1]+32:
            result[-1] = (result[-1][0],max(b,result[-1][1]))
        else:
            result.append((a,b))
    return result


class Cascade:
    name = "lab-candidate-cascade"

    def __init__(self, cheap, heavy, radius):
        self.cheap, self.heavy, self.radius = cheap,heavy,radius
        self.stats = Counter()

    def find(self,text):
        candidates = [(e.start_char,e.end_char) for e in self.cheap(text).ents]
        # Include capitalization candidates; never restrict solely to PERSON/ORG.
        candidates.extend(m.span() for m in re.finditer(
            r"\b[^\W\d_][\w'’.-]*",text) if m.group()[0].isupper())
        ranges = windows(text,candidates,self.radius)
        coverage = sum(b-a for a,b in ranges)
        # A miss by stage one remains possible even with this fallback.
        if not ranges or coverage >= 0.8*len(text):
            ranges = [(0,len(text))]
            self.stats["full_fallback"] += 1
        self.stats["documents"] += 1
        self.stats["document_chars"] += len(text)
        self.stats["stage2_chars"] += sum(b-a for a,b in ranges)
        self.stats["windows"] += len(ranges)
        found = set()
        for a,b in ranges:
            for f in self.heavy.find(text[a:b]):
                found.add((a+f.start,a+f.end,f.kind))
        return [Finding(a,b,k,self.name) for a,b,k in sorted(found)]

    def classify_fields(self,paths):
        return {}


if __name__ == "__main__":
    selftest()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    spacy.require_cpu()
    socket.socket.connect = block_network
    socket.socket.connect_ex = block_network
    socket.create_connection = block_network
    cheap = spacy.load("en_core_web_sm",enable=["tok2vec","ner"])
    path = Path(os.environ["GLINER_MODEL_PATH"]).parent/"ort-runtime"
    heavy = ONNXNameResolver(path,threads=2,threshold=0.4)
    sets = {s:json.loads(Path(f"benchmarks/corpus/set_{s}.json").read_text(
        encoding="utf-8").replace("<join>","")) for s in "abcd"}
    train = [d for s in "abc" for d in sets[s]]
    probe = "Amelia Finch works at Northwind Robotics."
    assert {(f.kind, f.start,f.end) for f in heavy.find(probe)} >= {
        ("PERSON",0,12),("ORG",22,40)}
    base = evaluate(train,heavy)
    print(json.dumps({"split":"ABC","mode":"full","metrics":base}),flush=True)
    qualified = []
    for radius in (48,96,160):
        resolver = Cascade(cheap,heavy,radius)
        scores = evaluate(train,resolver)
        print(json.dumps({"split":"ABC","radius":radius,"metrics":scores,
                          "window_stats":dict(resolver.stats)}),flush=True)
        if scores["full_recall_pct"]>=95 and scores["extra_values"]<=base["extra_values"]:
            qualified.append((radius,scores))
    if qualified:
        chosen = min(qualified,key=lambda row:row[1]["mean_ms"])[0]
        resolver = Cascade(cheap,heavy,chosen)
        scores = evaluate(sets["d"],resolver)
        print(json.dumps({"split":"D","radius":chosen,"metrics":scores,
                          "window_stats":dict(resolver.stats)}),flush=True)
    else:
        print(json.dumps({"selection":"no_cascade_qualified"}),flush=True)
    print(json.dumps({"split":"D","mode":"full","metrics":evaluate(sets["d"],heavy)}),flush=True)
