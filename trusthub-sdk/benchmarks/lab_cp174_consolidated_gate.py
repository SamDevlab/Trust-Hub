"""Exercise CP174's resolver through the actual vault pipeline."""
import argparse
import hashlib
import json
import socket
import statistics
import time
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from lab_cp147_metric_audit import score_document
from lab_cp162_calibration import blocked
from lab_cp174_consolidated_resolver import ConsolidatedResolver
from trusthub.exceptions import VaultResolverError
from trusthub.vault import (
    AMOUNT_PATTERNS, DEFAULT_PATTERNS, PatternResolver, SemanticTokenizer, TokenVault,
)


def check(resolver):
    assert list(resolver.find("")) == []
    assert list(resolver.find(" \n\t")) == []
    assert resolver.classify_fields(["$.name"]) == {}
    probe = "Amelia Finch works at Northwind Robotics."
    for result in resolver.find(probe):
        assert 0 <= result.start < result.end <= len(probe)
    for value in (None, 0, []):
        try:
            resolver.find(value)
        except VaultResolverError as exc:
            assert str(exc) == "Experimental local detection failed"
        else:
            raise AssertionError("Invalid input accepted")
    with patch("lab_cp174_consolidated_resolver.detect", side_effect=ValueError("private probe")):
        try:
            resolver.find("probe")
        except VaultResolverError as exc:
            assert "private probe" not in str(exc)
        else:
            raise AssertionError("Detection error not propagated")
    with patch("lab_cp174_consolidated_resolver.detect", return_value={(0,999,"PERSON")}):
        try:
            resolver.find("probe")
        except VaultResolverError:
            pass
        else:
            raise AssertionError("Invalid offset accepted")


class DigestResolver:
    def __init__(self, resolver):
        self.resolver = resolver
        self.name = resolver.name
        self.digest = hashlib.sha256()

    def find(self, text):
        findings = list(self.resolver.find(text))
        spans = sorted((f.start,f.end,f.kind) for f in findings)
        self.digest.update(json.dumps(spans,separators=(",",":")).encode()+b"\n")
        return findings

    def classify_fields(self, paths):
        return self.resolver.classify_fields(paths)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("artifact",type=Path)
    args=p.parse_args()
    socket.socket.connect = socket.socket.connect_ex = socket.create_connection = blocked
    resolver = ConsolidatedResolver(args.artifact)
    check(resolver)
    wrapper = DigestResolver(resolver)
    rules = PatternResolver(DEFAULT_PATTERNS+AMOUNT_PATTERNS,strict=True)
    total, timings = Counter(), []
    for s in "abcd":
        docs=json.loads(Path(f"benchmarks/corpus/set_{s}.json").read_text(
            encoding="utf-8").replace("<join>",""))
        for doc in docs:
            vault=TokenVault()
            start=time.perf_counter()
            output=SemanticTokenizer(vault,[rules,wrapper]).tokenize(doc["text"])
            timings.append((time.perf_counter()-start)*1000)
            total.update(score_document(doc,output,vault))
            labels=[i["value"] for i in doc["sensitive"]]
            total["extra_values"]+=sum(not any(v in x or x in v for x in labels)
                                       for _,v in vault.known_values())
    if len(timings)!=400 or wrapper.digest.hexdigest()!="92181f7e776c61fc45109448cfdd08602033a5cf1af341b5916fb27765214bb6":
        raise ValueError("CP163 detection parity failed")
    for k,v in {"total":661,"fully_hidden":638,"legacy_hidden":652,
                "extra_values":1064,"extra_nonspace_chars":8876}.items():
        if total[k]!=v:
            raise ValueError("CP163 metric parity failed: "+k)
    print(json.dumps({"consolidated_parity":True,"documents":len(timings),
        "findings_sha256":wrapper.digest.hexdigest(),"metrics":dict(total),
        "mean_ms":statistics.mean(timings),"p95_ms":statistics.quantiles(timings,n=100)[94],
        "unicode_default":False,"automatic_promotion":False}),flush=True)


if __name__=="__main__":
    main()
