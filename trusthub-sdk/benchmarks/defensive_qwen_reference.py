"""CP197: fixed-shard local normal-case Qwen reference for defense qualification.

Only the same synthetic A-D documents used by the defensive evaluation.
No new adversarial content, no set E, no reference output text in logs.
"""
import argparse
import hashlib
import ipaddress
import json
import signal
import socket
from pathlib import Path

from lab_defensive_metrics import _run, _summary, redaction_metrics
from local_compact_names import REFERENCE, load
from trusthub.vault import LocalModelResolver, PatternResolver


def loopback(host):
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except (ValueError, TypeError):
        return False


def guard():
    connect = socket.socket.connect
    connect_ex = socket.socket.connect_ex
    resolve = socket.getaddrinfo
    create = socket.create_connection
    def check(address):
        if not isinstance(address, tuple) or not loopback(address[0]):
            raise RuntimeError("Only loopback model connections are allowed")
    def local_connect(sock, address):
        check(address)
        return connect(sock, address)
    def local_connect_ex(sock, address):
        check(address)
        return connect_ex(sock, address)
    def local_create(address, *a, **kw):
        check(address)
        return create(address, *a, **kw)
    def local_resolve(host, *a, **kw):
        if not loopback(host):
            raise RuntimeError("External DNS disabled")
        return resolve(host, *a, **kw)
    socket.socket.connect = local_connect
    socket.socket.connect_ex = local_connect_ex
    socket.create_connection = local_create
    socket.getaddrinfo = local_resolve


def timeout(*args):
    raise TimeoutError("Reference document exceeded its time budget")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--shard", type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    refs = {r[0]: r[1] for r in REFERENCE}
    if args.shard not in refs:
        raise ValueError("Unregistered comparison shard")
    docs = load("abcd")[args.shard::100]
    digest = hashlib.sha256(json.dumps(docs,ensure_ascii=False,sort_keys=True,
                                       separators=(",",":")).encode()).hexdigest()
    if len(docs)!=4 or digest != refs[args.shard]:
        raise ValueError("Reference input mismatch")
    guard()
    resolver = LocalModelResolver("qwen2.5:7b", timeout=300)
    rules = PatternResolver()
    signal.signal(signal.SIGALRM, timeout)
    rows=[]
    for i,doc in enumerate(docs):
        signal.alarm(400)
        try:
            run=_run(doc["text"],resolver,rules)
            metrics=redaction_metrics(doc,doc["text"],run["output"],run["vault"])
            rows.append({**metrics,"elapsed_ms":run["elapsed_ms"]})
            print(json.dumps({"reference_document_complete":i+1,"shard":args.shard}),flush=True)
        finally:
            signal.alarm(0)
    report={"cp197_reference":True,"shard":args.shard,"documents":len(docs),
            "inputs_sha256":digest,"model":"qwen2.5:7b","policy":"default",
            **_summary(rows),"independent_validation":False}
    args.out.write_text(json.dumps(report),encoding="utf-8")
    print(json.dumps(report),flush=True)


if __name__=="__main__":
    main()
