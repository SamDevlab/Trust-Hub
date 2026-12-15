"""CP182: evaluate compact BERT token classification, not a production resolver.

The ONNX export is pinned; downloads are a separate preparation step.
No corpus data goes to a model service. No tuning on set E.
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

from local_onnx_names import coverage

from trusthub.vault import (
    AMOUNT_PATTERNS,
    DEFAULT_PATTERNS,
    PatternResolver,
    SemanticTokenizer,
    TokenVault,
)
from trusthub.vault.local_onnx_names import _windows
from trusthub.vault.resolvers import Finding
from trusthub.vault.tokens import TOKEN

REPO = "onnx-community/bert-small-pii-detection-ONNX"
REVISION = "6cb4e77c2b2c7f81e731b88cffa9b7a6fc675a4c"
MODELS = {"fp32":"onnx/model.onnx", "int8":"onnx/model_int8.onnx"}
KINDS = {"PERSON":"PERSON","ORGANIZATION":"ORG"}
COMMERCIAL_LICENSES = {"apache-2.0", "mit", "bsd-2-clause", "bsd-3-clause"}


def blocked(*args, **kwargs):
    raise RuntimeError("Network disabled during inference")


def declared_license(readme):
    """Accept only an explicitly declared permissive commercial-use license."""
    lines = readme.splitlines()
    if not lines or lines[0].strip() != "---":
        raise ValueError("Model card has no YAML metadata")
    try:
        end = lines.index("---", 1)
    except ValueError as exc:
        raise ValueError("Model card metadata is incomplete") from exc
    match = next(
        (
            re.match(r"^license:\s*([A-Za-z0-9.-]+)\s*$", line)
            for line in lines[1:end]
            if line.startswith("license:")
        ),
        None,
    )
    license_name = match.group(1).lower() if match else ""
    if license_name not in COMMERCIAL_LICENSES:
        raise ValueError("Model card does not declare an accepted commercial-use license")
    return license_name


def prepare(root):
    from huggingface_hub import snapshot_download
    snapshot_download(
        REPO,
        revision=REVISION,
        token=False,
        local_dir=root,
        allow_patterns=["config.json", "tokenizer.json", "README.md", *MODELS.values()],
    )
    license_name = declared_license((root/"README.md").read_text(encoding="utf-8"))
    files = {}
    for name in ("config.json", "tokenizer.json", "README.md", *MODELS.values()):
        with (root/name).open("rb") as f:
            files[name] = hashlib.file_digest(f, "sha256").hexdigest()
    (root / "manifest.json").write_text(json.dumps(files), encoding="utf-8")
    provenance = {
        "repository": REPO,
        "revision": REVISION,
        "license": license_name,
        "sha256": files,
    }
    (root / "provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    print(
        json.dumps({"revision": REVISION, "license": license_name, "downloaded_sha256": files}),
        flush=True,
    )


def verify(root):
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if set(manifest) != {"config.json", "tokenizer.json", "README.md", *MODELS.values()}:
        raise ValueError("Unexpected manifest")
    provenance = json.loads((root / "provenance.json").read_text(encoding="utf-8"))
    if (
        provenance.get("repository") != REPO
        or provenance.get("revision") != REVISION
        or provenance.get("license") not in COMMERCIAL_LICENSES
        or provenance.get("sha256") != manifest
        or declared_license((root / "README.md").read_text(encoding="utf-8"))
        != provenance["license"]
    ):
        raise ValueError("Model provenance mismatch")
    for name, expected in manifest.items():
        with (root / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                raise ValueError("Artifact digest mismatch")


class Compact:
    name = "lab-compact-bert"

    def __init__(self, root, variant, threads):
        import onnxruntime as ort
        from tokenizers import Tokenizer
        verify(root)
        c = json.loads((root / "config.json").read_text(encoding="utf-8"))
        self.labels = {int(k): v for k, v in c["id2label"].items()}
        required_labels = {
            "B-PERSON",
            "I-PERSON",
            "B-ORGANIZATION",
            "I-ORGANIZATION",
            "O",
        }
        if not required_labels <= set(self.labels.values()):
            raise ValueError("Unexpected label schema")
        self.limit = min(512, int(c["max_position_embeddings"]))
        self.tok = Tokenizer.from_file(str(root / "tokenizer.json"))
        self.tok.no_truncation()
        self.tok.no_padding()
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(
            str(root / MODELS[variant]),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self.inputs = {x.name for x in self.sess.get_inputs()}
        if not {"input_ids", "attention_mask"} <= self.inputs <= {
            "input_ids",
            "attention_mask",
            "token_type_ids",
        }:
            raise ValueError("Unexpected model inputs")

    def find(self, text):
        import numpy as np
        spans = set()
        for offset, chunk in _windows(text):
            enc = self.tok.encode(chunk, add_special_tokens=True)
            if len(enc.ids) > self.limit:
                raise ValueError("Token budget exceeded")
            values = {
                "input_ids": enc.ids,
                "attention_mask": enc.attention_mask,
                "token_type_ids": enc.type_ids,
            }
            feed = {key: np.array([values[key]], dtype=np.int64) for key in self.inputs}
            logits = self.sess.run(["logits"], feed)[0]
            if (
                logits.shape != (1, len(enc.ids), len(self.labels))
                or not np.isfinite(logits).all()
            ):
                raise ValueError("Invalid logits")
            current = None
            predictions = logits[0].argmax(axis=-1)
            for (start, end), special, label_id in zip(
                enc.offsets, enc.special_tokens_mask, predictions, strict=True
            ):
                label = self.labels[int(label_id)]
                prefix, _, kind = label.partition("-")
                if special or start == end or kind not in KINDS:
                    if current:
                        spans.add(current)
                        current = None
                    continue
                if not 0 <= start < end <= len(chunk):
                    raise ValueError("Invalid offset")
                start, end = start + offset, end + offset
                entity_kind = KINDS[kind]
                if (
                    current
                    and current[2] == entity_kind
                    and prefix == "I"
                    and (start <= current[1] or text[current[1] : start].isspace())
                ):
                    current = (current[0], max(end, current[1]), entity_kind)
                else:
                    if current:
                        spans.add(current)
                    current = (start, end, entity_kind)
            if current:
                spans.add(current)
        return [Finding(start, end, kind, self.name) for start, end, kind in sorted(spans)]

    def classify_fields(self, paths):
        return {}


def evaluate(root,variant,threads):
    socket.socket.connect=socket.socket.connect_ex=socket.create_connection=blocked
    detector=Compact(root,variant,threads)
    detector.find("A routine administrative message.")
    rules=PatternResolver(DEFAULT_PATTERNS+AMOUNT_PATTERNS,strict=True)
    docs = [
        document
        for set_name in "abcd"
        for document in json.loads(
            Path(f"benchmarks/corpus/set_{set_name}.json")
            .read_text(encoding="utf-8")
            .replace("<join>", "")
        )
    ]
    if len(docs)!=400:
        raise ValueError("Corpus mismatch")
    times=[]
    totals=Counter()
    per_kind=Counter()
    for doc in docs:
        vault=TokenVault()
        start=time.perf_counter()
        output=SemanticTokenizer(vault,[rules,detector]).tokenize(doc["text"])
        times.append((time.perf_counter()-start)*1000)
        row=coverage(doc,output,vault)
        visible=TOKEN.sub(" ",output)
        labels=[x["value"] for x in doc["sensitive"]]
        row["legacy_hidden"]=0
        row["extra_values"] = sum(
            not any(value in label or label in value for label in labels)
            for _, value in vault.known_values()
        )
        for x in doc["sensitive"]:
            if x["kind"] in ("PERSON","ORG"):
                row["legacy_hidden"]+=int(x["value"] not in visible)
                per_kind[x["kind"] + "_total"] += 1
                per_kind[x["kind"] + "_hidden"] += int(x["value"] not in visible)
        totals.update(row)
    print(json.dumps({"compact_ner":True,"variant":variant,"threads":threads,"documents":len(docs),
        "mean_ms":statistics.mean(times),"p95_ms":statistics.quantiles(times,n=100)[94],
        "metrics":dict(totals),"by_kind":dict(per_kind),"automatic_promotion":False}),flush=True)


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
        evaluate(args.root,args.variant,args.threads)
