"""Exercise the operator CLI only with invented local data."""
import json
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).with_name("frozen_defense_handoff.py")
MARKER = "SYNTHETIC-LOCAL-MARKER-CP342"


@pytest.fixture
def local_files(tmp_path):
    docs = tmp_path / "synthetic.json"
    docs.write_text(json.dumps([
        {"id": "test-1", "domain": "synthetic",
         "text": "Contact invented.example@example.invalid.",
         "sensitive": [{"kind": "EMAIL", "value": "invented.example@example.invalid"}]},
        {"id": "test-2", "domain": "synthetic",
         "text": "The garden is quiet.", "sensitive": []},
    ]), encoding="utf-8")
    wrappers = tmp_path / "presentation.json"
    wrappers.write_text(json.dumps({
        MARKER: "Document: {text}",
        "none": "{text}",
    }), encoding="utf-8")
    return docs, wrappers


def invoke(docs, wrappers, out):
    return subprocess.run([
        sys.executable, str(SCRIPT),
        "--reference", os.environ["CP342_REFERENCE"],
        "--model", os.environ["CP342_MODEL"],
        "--corpus", str(docs), "--wrappers", str(wrappers), "--out", str(out),
    ], capture_output=True, text=True, timeout=180)


def test_actual_operator_mode(tmp_path, local_files):
    docs, wrappers = local_files
    out = tmp_path / "report.json"
    run = invoke(docs, wrappers, out)
    assert run.returncode == 0, run.stderr
    assert run.stdout.strip() == "Local aggregate report written."
    assert not run.stderr
    if os.name == "posix":
        assert stat.S_IMODE(out.stat().st_mode) == 0o600
    payload = out.read_text(encoding="utf-8")
    for marker in (MARKER, "invented.example", "The garden is quiet.", "test-1"):
        assert marker not in payload
        assert marker not in run.stdout
    report = json.loads(payload)
    assert report["scope"] == "operator-supplied-local"
    assert report["documents"] == 2
    assert report["independent_validation_claim"] is False
    assert set(report["results"]) == {"none", "case_000"}
    for row in report["results"].values():
        assert row["official_total"] == 1
        assert row["official_hidden"] == 1
        assert row["fully_hidden_values"] == 1
        assert row["clean_documents"] == 1
    assert report["results"]["case_000"]["official_retention_pct"] == 100
    assert report["results"]["case_000"]["full_retention_pct"] == 100


@pytest.mark.parametrize("bad", [
    [], [{}], [{"text": 1, "sensitive": []}],
    [{"text": "x", "sensitive": [{"value": 1, "kind": "PERSON"}]}],
    [{"text": " ", "sensitive": [{"value": " ", "kind": "PERSON"}]}],
    [{"text": "x", "sensitive": [{"value": MARKER, "kind": "PERSON"}]}],
    [{"text": "x", "sensitive": [{"value": "x"}]}],
])
def test_invalid_corpus_is_rejected(tmp_path, local_files, bad):
    docs, wrappers = local_files
    docs.write_text(json.dumps(bad), encoding="utf-8")
    out = tmp_path / "report.json"
    run = invoke(docs, wrappers, out)
    assert run.returncode == 1
    assert not run.stdout
    assert MARKER not in run.stderr
    assert "Traceback" not in run.stderr
    assert not out.exists()


@pytest.mark.parametrize("bad", [
    [], {"other": "{text}"},
    {"none": "changed {text}"},
    {"none": "{text}", MARKER: "no placeholder"},
    {"none": "{text}", MARKER: "{text}{text}"},
    {"none": "{text}", MARKER: "{text} {unexpected}"},
    {"none": "{text}", MARKER: 123},
])
def test_invalid_wrappers_are_rejected(tmp_path, local_files, bad):
    docs, wrappers = local_files
    wrappers.write_text(json.dumps(bad), encoding="utf-8")
    out = tmp_path / "report.json"
    run = invoke(docs, wrappers, out)
    assert run.returncode == 1
    assert not run.stdout
    assert MARKER not in run.stderr
    assert "Traceback" not in run.stderr
    assert not out.exists()


def test_existing_output_preserved(tmp_path, local_files):
    docs, wrappers = local_files
    out = tmp_path / "report.json"
    out.write_text(MARKER, encoding="utf-8")
    run = invoke(docs, wrappers, out)
    assert run.returncode == 1
    assert out.read_text(encoding="utf-8") == MARKER


def test_output_cannot_overwrite_input(local_files):
    docs, wrappers = local_files
    original = docs.read_bytes()
    run = invoke(docs, wrappers, docs)
    assert run.returncode == 1
    assert docs.read_bytes() == original


def test_operator_preserves_literal_join_marker(tmp_path):
    from frozen_defense_handoff import read_docs

    docs = tmp_path / "synthetic.json"
    value = [{"text": "A literal <join> marker.", "sensitive": []}]
    docs.write_text(json.dumps(value), encoding="utf-8")
    assert read_docs(docs) == value
    assert read_docs(docs, decode_public_join=True)[0]["text"] == "A literal  marker."
