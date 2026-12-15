"""CP180 development-only comparison of generated 8-bit projection models.
Do not use this loader in production. It deliberately accepts only a local
experiment-generated graph, not the production artifact's pinned hash.
"""
import argparse
import hashlib
import json
import re
import socket
import statistics
import time
from collections import Counter
from pathlib import Path
from threading import Lock

from cpu_runtime_probe import Capture, TimedSession
from local_onnx_names import coverage
from matmul8_prepare import verify_generated
from trusthub.vault.local_onnx_names import LocalONNXNameResolver, _Engine
from trusthub.vault.tokens import TOKEN
from trusthub.vault import (
    AMOUNT_PATTERNS, DEFAULT_PATTERNS, PatternResolver, SemanticTokenizer, TokenVault,
)


def blocked(*args, **kwargs):
    raise RuntimeError("Network disabled during inference")


def mask_and_gold(doc, output, vault):
    text = doc["text"]
    mask = bytearray(len(text))
    pos = out = 0
    for match in TOKEN.finditer(output):
        literal = output[out:match.start()]
        if text[pos:pos+len(literal)] != literal:
            raise ValueError("Round-trip mismatch")
        pos += len(literal)
        value = vault.value_of(match.group())
        if value is None:
            value = match.group()
        else:
            mask[pos:pos+len(value)] = bytes([1])*len(value)
        if text[pos:pos+len(value)] != value:
            raise ValueError("Round-trip mismatch")
        pos += len(value)
        out = match.end()
    if text[pos:] != output[out:] or len(mask) != len(text):
        raise ValueError("Round-trip mismatch")
    gold = bytearray(len(text))
    for item in doc["sensitive"]:
        if not item["value"]:
            raise ValueError("Empty gold annotation")
        for match in re.finditer(re.escape(item["value"]), text):
            a,b = match.span()
            gold[a:b] = bytes([1])*(b-a)
    return mask, gold


def main():
    p = argparse.ArgumentParser()
    p.add_argument("artifact", type=Path)
    p.add_argument("record", type=Path)
    p.add_argument("--threads", type=int, choices=range(1,9), default=2)
    p.add_argument("--compare", action="store_true")
    p.add_argument("--tag", required=True)
    args = p.parse_args()
    docs = [d for s in "abcd" for d in json.loads(
        Path(f"benchmarks/corpus/set_{s}.json").read_text(
            encoding="utf-8").replace("<join>",""))]
    if len(docs) != 400:
        raise ValueError("Corpus mismatch")
    socket.socket.connect = socket.socket.connect_ex = socket.create_connection = blocked
    start = time.perf_counter()
    if args.compare:
        verify_generated(args.artifact)
        resolver = LocalONNXNameResolver.__new__(LocalONNXNameResolver)
        resolver._engine = _Engine(args.artifact, threads=args.threads)
        resolver._lock = Lock()
    else:
        resolver = LocalONNXNameResolver(args.artifact, threads=args.threads)
    load_ms = (time.perf_counter()-start)*1000
    timed = TimedSession(resolver._engine.session)
    resolver._engine.session = timed
    resolver.find("A routine administrative message.")
    timed.elapsed = 0.0
    wrapped = Capture(resolver)
    rules = PatternResolver(DEFAULT_PATTERNS+AMOUNT_PATTERNS,strict=True)
    baseline = json.loads(args.record.read_text()) if args.compare else None
    if baseline is not None and len(baseline) != len(docs):
        raise ValueError("Baseline count mismatch")
    rows, totals, times = [], Counter(), []
    for i,doc in enumerate(docs):
        text = doc["text"]
        vault = TokenVault()
        start = time.perf_counter()
        output = SemanticTokenizer(vault,[rules,wrapped]).tokenize(text)
        times.append((time.perf_counter()-start)*1000)
        row = coverage(doc,output,vault)
        visible = TOKEN.sub(" ",output)
        labels = [x["value"] for x in doc["sensitive"]]
        row["legacy_hidden"] = sum(x["value"] not in visible for x in doc["sensitive"]
                                  if x["kind"] in ("PERSON","ORG"))
        row["extra_values"] = sum(not any(v in x or x in v for x in labels)
                                   for _,v in vault.known_values())
        mask,gold = mask_and_gold(doc,output,vault)
        identity = hashlib.sha256(json.dumps(doc,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
        if baseline is not None:
            previous = baseline[i]
            if previous["id"] != identity:
                raise ValueError("Document identity mismatch")
            old = bytes.fromhex(previous["mask"])
            lost = sum(bool(g and b and not a and not c.isspace())
                       for g,b,a,c in zip(gold,old,mask,text,strict=True))
            row["lost_gold_chars"] = lost
            row["documents_losing_gold"] = int(lost>0)
        rows.append({"id":identity,"mask":mask.hex()})
        totals.update(row)
    digest = wrapped.digest.hexdigest()
    if not args.compare:
        if digest != "92181f7e776c61fc45109448cfdd08602033a5cf1af341b5916fb27765214bb6" or any(totals[k]!=v for k,v in
            {"names_total":661,"names_fully_hidden":638,"legacy_hidden":652,"extra_values":1064}.items()):
            raise ValueError("Baseline parity failed")
        args.record.write_text(json.dumps(rows),encoding="utf-8")
    gate = (totals["lost_gold_chars"]==0 and totals["names_fully_hidden"]>=638
            and totals["legacy_hidden"]>=652 and totals["extra_values"]<=1064
            and totals["extra_nonspace_chars"]<=8876)
    print(json.dumps({"matmul8_probe":True,"tag":args.tag,"threads":args.threads,
        "documents":len(docs),"load_ms":load_ms,"mean_ms":statistics.mean(times),
        "p95_ms":statistics.quantiles(times,n=100)[94],
        "onnx_mean_ms":1000*timed.elapsed/len(docs),"findings_sha256":digest,
        "metrics":dict(totals),"quality_gate":gate,"under_100ms":statistics.mean(times)<100,
        "automatic_promotion":False}),flush=True)


if __name__=="__main__":
    main()
