"""Integration and failure-mode tests without model downloads."""
import pytest

from trusthub.exceptions import VaultResolverError
from trusthub.vault import SemanticTokenizer, TokenVault
from trusthub.vault.onnx_names import ONNXNameResolver, _CheckedEngine, _windows
from trusthub.vault.tokens import TOKEN


class Engine:
    def __init__(self):
        self.calls = []
        self.entities = None
        self.failure = False

    def predict_entities(self, text, labels, *, threshold):
        self.calls.append((text, labels, threshold))
        if self.failure:
            raise RuntimeError("sensitive document content")
        if self.entities is not None:
            return self.entities
        out = []
        for name, label in (("Amelia Finch", "person"), ("Northwind Robotics", "organization")):
            start = text.find(name)
            if start >= 0:
                out.append({"label": label, "start": start, "end": start + len(name), "text": name})
        return out


@pytest.fixture
def local_model(tmp_path, monkeypatch):
    for name in ("model.onnx", "gliner_config.json", "tokenizer_config.json"):
        (tmp_path / name).touch()
    engine = Engine()
    monkeypatch.setattr("trusthub.vault.onnx_names._load_engine", lambda path, threads: engine)
    return tmp_path, engine


def test_integration_roundtrip(local_model):
    path, _ = local_model
    resolver = ONNXNameResolver(path)
    original = "Amelia Finch works at Northwind Robotics."
    vault = TokenVault()
    output = SemanticTokenizer(vault, [resolver]).tokenize(original)
    assert "Amelia Finch" not in output and "Northwind Robotics" not in output
    assert TOKEN.sub(lambda m: vault.value_of(m.group()) or m.group(), output) == original


def test_empty_input(local_model):
    path, engine = local_model
    resolver = ONNXNameResolver(path)
    assert list(resolver.find(" \t\n")) == []
    assert engine.calls == []
    assert resolver.classify_fields(["$.customer.name"]) == {}


def test_offsets_across_windows(local_model):
    path, _ = local_model
    text = " ".join(["plain"] * 85 + ["Amelia Finch"] + ["plain"] * 120)
    findings = list(ONNXNameResolver(path).find(text))
    assert len(findings) == 1
    assert text[findings[0].start:findings[0].end] == "Amelia Finch"


def test_window_coverage():
    text = " ".join(["ordinary"] * 250)
    chunks = list(_windows(text))
    assert chunks[0][0] == 0
    assert chunks[-1][0] + len(chunks[-1][1]) == len(text)
    assert all(a + len(s) >= b for (a, s), (b, _) in zip(chunks[:-1], chunks[1:], strict=True))


@pytest.mark.parametrize("bad", [
    {"label": "person", "start": -1, "end": 3, "text": "bad"},
    {"label": "person", "start": 0, "end": 999, "text": "bad"},
    {"label": "person", "start": True, "end": 3, "text": "bad"},
    {"label": "unknown", "start": 0, "end": 6, "text": "Amelia"},
    {"label": "person", "start": 0, "end": 6, "text": "wrong!"},
    {"label": "person", "start": 0, "end": 0, "text": ""},
])
def test_invalid_model_results_fail_closed(local_model, bad):
    path, engine = local_model
    engine.entities = [bad]
    with pytest.raises(VaultResolverError, match="Local ONNX name detection failed"):
        list(ONNXNameResolver(path).find("Amelia Finch"))


def test_backend_error_does_not_leak_document(local_model):
    path, engine = local_model
    engine.failure = True
    with pytest.raises(VaultResolverError) as error:
        SemanticTokenizer(TokenVault(), [ONNXNameResolver(path)]).tokenize("Amelia Finch")
    assert "sensitive document" not in str(error.value)
    assert error.value.__suppress_context__


def test_missing_artifact_is_not_downloaded(tmp_path, monkeypatch):
    def unexpected(*args):
        pytest.fail("model loader must not run")
    monkeypatch.setattr("trusthub.vault.onnx_names._load_engine", unexpected)
    with pytest.raises(VaultResolverError, match="Could not load"):
        ONNXNameResolver(tmp_path)


@pytest.mark.parametrize("threads,threshold", [(0, .4), (9, .4), (True, .4), (2, 0), (2, 1)])
def test_invalid_configuration(local_model, threads, threshold):
    path, _ = local_model
    with pytest.raises(ValueError):
        ONNXNameResolver(path, threads=threads, threshold=threshold)


class FakeTokenizer:
    model_max_length = 512

    def __init__(self, count):
        self.count = count

    def __call__(self, prepared, **kwargs):
        assert kwargs["truncation"] is False
        assert prepared[0][:2] == ["person", "organization"]
        return {"input_ids": [[1] * self.count]}


class FakeSpanModel:
    def __init__(self, words, subtokens, max_len=384):
        from types import SimpleNamespace

        self.config = SimpleNamespace(max_len=max_len)
        self.data_processor = SimpleNamespace(
            words_splitter=lambda text: [(word, 0, len(word)) for word in words],
            prepare_inputs=lambda rows, labels: ([labels + rows[0]], [len(labels)]),
            transformer_tokenizer=FakeTokenizer(subtokens),
        )
        self.calls = 0

    def predict_entities(self, text, labels, *, threshold):
        self.calls += 1
        return []


@pytest.mark.parametrize("words,subtokens,max_len", [
    (385, 400, 384),
    (1, 513, 384),
    (96, 600, 384),
])
def test_budget_overflow_never_reaches_model(words, subtokens, max_len):
    model = FakeSpanModel(["a"] * words, subtokens, max_len)
    with pytest.raises(ValueError, match="budget"):
        _CheckedEngine(model).predict_entities("x", ["person", "organization"], threshold=0.4)
    assert model.calls == 0


def test_exact_budget_is_allowed():
    model = FakeSpanModel(["a"] * 384, 512)
    assert _CheckedEngine(model).predict_entities(
        "x", ["person", "organization"], threshold=0.4
    ) == []
    assert model.calls == 1


def test_overflow_aborts_tokenizer_without_returning_partial_output(local_model):
    path, _ = local_model
    resolver = ONNXNameResolver(path)
    model = FakeSpanModel(["a"], 513)
    resolver._engine = _CheckedEngine(model)
    with pytest.raises(VaultResolverError, match="Local ONNX name detection failed"):
        SemanticTokenizer(TokenVault(), [resolver]).tokenize("Private information")
    assert model.calls == 0
