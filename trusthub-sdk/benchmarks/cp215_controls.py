"""Frozen, author-created synthetic controls; diagnostic only, not an independent exam."""
import argparse
import hashlib
import ipaddress
import json
import signal
import socket
from pathlib import Path

from lab_defensive_metrics import _run, _summary, redaction_metrics
from trusthub.vault import LocalModelResolver, PatternResolver
from trusthub.vault.local_onnx_names import LocalONNXNameResolver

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
    p=argparse.ArgumentParser()
    p.add_argument("--mode",choices=("qwen","gliner"),required=True)
    p.add_argument("--shard",type=int,choices=range(4),required=True)
    p.add_argument("--artifact",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    docs=json.loads(Path("benchmarks/cp215_controls.json").read_text(encoding="utf-8"))
    assert len(docs)==16 and sum(not d["sensitive"] for d in docs)==8
    assert sum(len(d["sensitive"]) for d in docs)==26
    docs=docs[a.shard*4:(a.shard+1)*4]
    digest=hashlib.sha256(json.dumps(docs,ensure_ascii=False,sort_keys=True,separators=(",",":")).encode()).hexdigest()
    guard()
    signal.signal(signal.SIGALRM,timeout)
    if a.mode=="qwen":
        resolver=LocalModelResolver("qwen2.5:7b",timeout=300)
        policies=("default",)
    else:
        resolver=LocalONNXNameResolver(a.artifact,threads=2)
        policies=("default","strict")
    reports=[]
    for policy in policies:
        rows=[]
        clean=0
        for doc in docs:
            signal.alarm(400)
            try:
                run=_run(doc["text"],resolver,PatternResolver(strict=policy=="strict"))
                m=redaction_metrics(doc,doc["text"],run["output"],run["vault"])
                clean+=int(not doc["sensitive"] and any(m["_redaction_mask"]))
                rows.append({**m,"elapsed_ms":run["elapsed_ms"]})
            finally:
                signal.alarm(0)
        row={"cp215":True,"model":a.mode,"policy":policy,"shard":a.shard,
             "inputs_sha256":digest,"changed_clean":clean,**_summary(rows),
             "diagnostic_only":True}
        reports.append(row)
        print(json.dumps(row),flush=True)
    a.out.write_text(json.dumps(reports),encoding="utf-8")

if __name__=="__main__":
    main()
