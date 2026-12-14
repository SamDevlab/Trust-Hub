"""Experimental opt-in local ONNX name detector.

The caller supplies trusted, pre-exported GLiNER artifacts. No model download
is performed by this adapter. Run in an offline environment when handling
sensitive documents. The default vault configuration is unchanged.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from threading import Lock
from typing import Any, Protocol

from trusthub.exceptions import VaultResolverError
from trusthub.vault.resolvers import Finding


class _NameEngine(Protocol):
    def predict_entities(
        self, text: str, labels: list[str], *, threshold: float
    ) -> Sequence[Mapping[str, object]]: ...


class _CheckedEngine:
    """Reject a chunk before GLiNER can silently truncate its tokens.

    Uses the actual processor and label prompt of the pinned span model.
    The 512-subtoken cap is specific to the qualified DeBERTa backbone.
    """

    def __init__(self, model: Any) -> None:
        self._model = model

    def predict_entities(
        self, text: str, labels: list[str], *, threshold: float
    ) -> Sequence[Mapping[str, object]]:
        processor = self._model.data_processor
        words = [word for word, _, _ in processor.words_splitter(text)]
        if len(words) > self._model.config.max_len:
            raise ValueError("Chunk exceeds model word budget")
        prepared, _ = processor.prepare_inputs([words], labels)
        tokenizer = processor.transformer_tokenizer
        encoded = tokenizer(
            prepared, is_split_into_words=True, truncation=False, padding=False
        )
        limit = min(512, int(tokenizer.model_max_length))
        if not 0 < limit or len(encoded["input_ids"][0]) > limit:
            raise ValueError("Chunk exceeds model subtoken budget")
        return self._model.predict_entities(text, labels, threshold=threshold)


def _load_engine(directory: Path, threads: int) -> _NameEngine:
    # Heavy dependencies remain optional and are imported only when requested.
    from gliner import GLiNER
    from onnxruntime import GraphOptimizationLevel, SessionOptions

    options = SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.graph_optimization_level = GraphOptimizationLevel.ORT_ENABLE_ALL
    model = GLiNER.from_pretrained(
        str(directory),
        runtime="onnxruntime",
        onnx_model_file="model.onnx",
        session_options=options,
        map_location="cpu",
        local_files_only=True,
        load_tokenizer=True,
    )
    return _CheckedEngine(model)


def _windows(text: str) -> Iterable[tuple[int, str]]:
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


class ONNXNameResolver:
    """Detect PERSON and ORG using trusted local GLiNER ONNX artifacts.

    Combine with PatternResolver for other types of sensitive values.
    Recognition is probabilistic; it does not guarantee complete redaction.
    The 96-word windows match the experimental benchmark; unusually fragmented
    inputs that exceed the actual model token budget are rejected, not truncated.
    Names crossing window boundaries still require qualification.
    """

    name = "local-onnx-names"

    def __init__(
        self, directory: str | Path, *, threads: int = 2, threshold: float = 0.4
    ) -> None:
        if type(threads) is not int or not 1 <= threads <= 8:
            raise ValueError("threads must be an integer from 1 through 8")
        if not 0 < threshold < 1:
            raise ValueError("threshold must be between zero and one")
        try:
            path = Path(directory).resolve(strict=True)
            required = ("model.onnx", "gliner_config.json", "tokenizer_config.json")
            if not path.is_dir() or not all((path / f).is_file() for f in required):
                raise ValueError("Missing local model files")
            self._engine = _load_engine(path, threads)
        except Exception:
            # Do not propagate third-party exception text or filesystem details.
            raise VaultResolverError("Could not load the local ONNX name detector") from None
        self._threshold = threshold
        self._lock = Lock()

    def find(self, text: str) -> Iterable[Finding]:
        found: set[tuple[int, int, str]] = set()
        try:
            with self._lock:
                for offset, chunk in _windows(text):
                    for entity in self._engine.predict_entities(
                        chunk, ["person", "organization"], threshold=self._threshold
                    ):
                        label = entity["label"]
                        start, end = entity["start"], entity["end"]
                        if (
                            not isinstance(label, str)
                            or label not in ("person", "organization")
                            or type(start) is not int
                            or type(end) is not int
                            or not 0 <= start < end <= len(chunk)
                            or chunk[start:end] != entity["text"]
                        ):
                            raise ValueError("Invalid model entity")
                        kind = "PERSON" if label == "person" else "ORG"
                        found.add((offset + start, offset + end, kind))
        except Exception:
            # Do not expose partial findings or model errors containing document text.
            raise VaultResolverError("Local ONNX name detection failed") from None
        return [Finding(a, b, k, self.name) for a, b, k in sorted(found)]

    def classify_fields(self, paths: Sequence[str]) -> Mapping[str, str]:
        return {}
