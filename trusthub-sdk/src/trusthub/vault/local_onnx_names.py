"""Opt-in CPU name detection for the qualified GLiNER ONNX artifact.

Preprocessing and span-decoding semantics derived from GLiNER v0.2.30
(Apache-2.0): https://github.com/urchade/GLiNER/tree/v0.2.30/gliner
No network or model downloads in this resolver. This probabilistic detector
does not guarantee complete redaction. The caller must supply the pinned
trusted local artifact, keep it read-only, and configure other sensitive
value resolvers independently.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from threading import Lock

from trusthub.exceptions import VaultResolverError
from trusthub.vault.resolvers import Finding

LABELS = ("person", "organization")
KINDS = ("PERSON", "ORG")
INPUTS = {"input_ids", "attention_mask", "words_mask", "text_lengths",
          "span_idx", "span_mask"}
WORDS = re.compile(r"\w+(?:[-_]\w+)*|\S")
CONFIG = (0.45, 0.4, 1, 0.25, 0.8)
# Independently pinned hashes: do not trust a manifest supplied alongside a model.
ARTIFACT_HASHES = {
    "gliner_config.json": "2cd8a231b36e83b8c974215bfc8dbecc2788b0d45527d5e035e9592b65435ec0",
    "model.onnx": "06c45d473354be630c1549ff9f3b58d8f8562214d4311bb4b0e6f34739e5f7c6",
    "tokenizer.json": "08bb5853718f4a829fa9ce773d7984f7f3f6a7073fdc82a07a382675c5061ba6",
    "tokenizer_config.json": "102b490a695c615cb6540a8301823fd13257edb144d0b36d88f766f77349f512",
}


def _verify_artifact(root):
    if not root.is_dir():
        raise ValueError("Expected local directory")
    for name, expected in ARTIFACT_HASHES.items():
        path = root / name
        if path.is_symlink() or not path.is_file():
            raise ValueError("Missing or linked artifact")
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != expected:
            raise ValueError("Artifact digest mismatch")


def _windows(text):
    words = list(re.finditer(r"\S+", text))
    if len(words) <= 96:
        if words:
            yield 0, text
        return
    for first in range(0, len(words), 80):
        last = min(first + 96, len(words))
        start, end = words[first].start(), words[last - 1].end()
        yield start, text[start:end]
        if last == len(words):
            break


class _Engine:
    def __init__(self, target, threads=2):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.config = json.loads((target/"gliner_config.json").read_text())
        c = self.config
        for key, value in (("words_splitter_type","whitespace"),
                           ("subtoken_pooling","first"),
                           ("logit_temperature",1.0),("logit_bias",0.0),
                           ("use_calibrator",False)):
            if c.get(key, value) != value:
                raise ValueError("Unsupported model configuration")
        if c.get("precomputed_prompts_mode") or c.get("id_to_classes"):
            raise ValueError("Unsupported prompt configuration")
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
        if {i.name for i in self.session.get_inputs()} != INPUTS or [o.name for o in self.session.get_outputs()] != ["logits"]:
            raise ValueError("Unexpected model interface")

    def feed(self, text):
        import numpy as np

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

def _decode(offset, matches, scores, thresholds):
    import numpy as np

    if not np.isfinite(scores).all():
        raise ValueError("Non-finite score")
    candidates = []
    n = len(matches)
    for a, w, c in np.argwhere(scores > np.asarray(thresholds, dtype=scores.dtype)):
        a, w, c = map(int, (a, w, c))
        b = a + w
        if b < n:
            candidates.append((float(scores[a, w, c]), a, b, c))
    selected = []
    for _, a, b, c in sorted(candidates, key=lambda row: -row[0]):
        if not any(a <= y and x <= b for x, y, _ in selected):
            selected.append((a, b, c))
    return {(offset + matches[a].start(), offset + matches[b].end(), KINDS[c])
            for a, b, c in selected}


def _infer(engine, text):
    import numpy as np

    chunks = []
    for offset, part in _windows(text):
        matches, feed = engine.feed(part)
        if feed is None:
            continue
        logits = engine.session.run(["logits"], feed)[0]
        if logits.shape != (1, len(matches), engine.width, 2):
            raise ValueError("Unexpected model output shape")
        if not np.isfinite(logits).all():
            raise ValueError("Non-finite logits")
        scores = 1 / (1 + np.exp(-np.clip(logits[0], -80, 80)))
        chunks.append((offset, matches, scores))
    return chunks


def _refine(offset, matches, scores, config):
    person, org, extension, floor, ratio = config
    spans = _decode(offset, matches, scores, (person, org))
    if not extension:
        return spans
    starts = {m.start() + offset: i for i, m in enumerate(matches)}
    ends = {m.end() + offset: i for i, m in enumerate(matches)}
    chosen = sorted((starts[a], ends[b], KINDS.index(k)) for a, b, k in spans)
    # Only expand a selected entity if a containing span of the same type
    # has independent model support. Never consume an adjacent selection.
    for i, (a, b, c) in enumerate(chosen):
        base_score = float(scores[a, b - a, c])
        options = []
        for left in range(max(0, a - extension), a + 1):
            for right in range(b, min(len(matches), b + extension + 1)):
                added = a - left + right - b
                width = right - left
                if not 1 <= added <= extension or width >= scores.shape[1]:
                    continue
                confidence = float(scores[left, width, c])
                if confidence < max(floor, ratio * base_score):
                    continue
                if any(left <= y and x <= right
                       for j, (x, y, _) in enumerate(chosen) if i != j):
                    continue
                options.append((confidence, -added, left, right))
        if options:
            _, _, left, right = max(options)
            chosen[i] = (left, right, c)
    return {(offset + matches[a].start(), offset + matches[b].end(), KINDS[c])
            for a, b, c in chosen}


class LocalONNXNameResolver:
    """CPU-only, opt-in PERSON/ORG detector; fails closed on invalid inputs."""

    name = "local-onnx-names"

    def __init__(self, directory: str | Path, *, threads: int = 2):
        if type(threads) is not int or not 1 <= threads <= 8:
            raise ValueError("threads must be an integer from 1 through 8")
        try:
            root = Path(directory).resolve(strict=True)
            _verify_artifact(root)
            self._engine = _Engine(root, threads=threads)
        except Exception:
            raise VaultResolverError("Could not load local ONNX detector") from None
        self._lock = Lock()

    def find(self, text):
        try:
            if not isinstance(text, str):
                raise TypeError("Text must be a string")
            with self._lock:
                spans = set()
                for offset, matches, scores in _infer(self._engine, text):
                    spans.update(_refine(offset, matches, scores, CONFIG))
                result = []
                for a, b, kind in sorted(spans):
                    if (type(a) is not int or type(b) is not int
                            or not 0 <= a < b <= len(text) or kind not in KINDS):
                        raise ValueError("Invalid finding")
                    result.append(Finding(a, b, kind, self.name))
                return result
        except Exception:
            raise VaultResolverError("Local ONNX detection failed") from None

    def classify_fields(self, paths):
        return {}
