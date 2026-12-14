"""Run upstream measure() using the candidate and no names on file.

This uses exactly the official strict-pattern composition. No corpus E is read.
The supplementary metric benchmark remains separate.
"""
import argparse
import json
import os
import socket
from pathlib import Path

import torch
from sensitive_values import EVERYTHING, measure
from trusthub.vault import PatternResolver
from trusthub.vault.onnx_names import ONNXNameResolver
from lab_cp150_onnx_runtime import block_network, manifest


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--artifact",type=Path,required=True)
    args = p.parse_args()
    target = args.artifact
    assert manifest(target) == json.loads((target/"sha256.json").read_text())
    socket.socket.connect = block_network
    socket.socket.connect_ex = block_network
    socket.create_connection = block_network
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    resolver = ONNXNameResolver(target,threads=2)
    docs = [r for s in "abcd" for r in json.loads(
        Path(f"benchmarks/corpus/set_{s}.json").read_text(
            encoding="utf-8").replace("<join>",""))]
    assert len(docs)==400
    result = measure(docs,[PatternResolver(EVERYTHING,strict=True),resolver])
    print(json.dumps({"official_measure":result}),flush=True)
    assert result["stopped_by_an_error"]==0
    for kind in ("PERSON","ORG"):
        hidden,total = map(int,result["by_kind"][kind].split("/"))
        print(json.dumps({"kind":kind,"hidden":hidden,"total":total}),flush=True)


if __name__=="__main__":
    main()
