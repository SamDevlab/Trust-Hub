"""Unit tests for the opt-in name resolver; no model download required."""
from unittest.mock import patch
from threading import Lock

import pytest

from trusthub.exceptions import VaultResolverError
from trusthub.vault.local_onnx_names import LocalONNXNameResolver, _windows, _verify_artifact


def test_requires_pinned_local_artifact(tmp_path):
    with pytest.raises(VaultResolverError, match="Could not load local ONNX detector"):
        LocalONNXNameResolver(tmp_path)
    with pytest.raises(ValueError):
        LocalONNXNameResolver(tmp_path, threads=True)


def test_manifest_cannot_override_pin(tmp_path):
    (tmp_path / "sha256.json").write_text("{}")
    with pytest.raises(ValueError):
        _verify_artifact(tmp_path)


def test_window_offsets():
    text = " ".join(["ordinary"]*230)
    parts = list(_windows(text))
    assert len(parts) == 3
    assert all(text[start:start+len(part)] == part for start, part in parts)
    assert parts[0][0] == 0
    assert parts[-1][0]+len(parts[-1][1]) == len(text)
    assert list(_windows("  ")) == []


def resolver_stub():
    resolver = LocalONNXNameResolver.__new__(LocalONNXNameResolver)
    resolver._engine = object()
    resolver._lock = Lock()
    return resolver


def test_sanitized_failure():
    resolver = resolver_stub()
    with patch("trusthub.vault.local_onnx_names._infer", side_effect=ValueError("private")):
        with pytest.raises(VaultResolverError, match="^Local ONNX detection failed$"):
            resolver.find("private")
    with pytest.raises(VaultResolverError):
        resolver.find(None)


def test_no_partial_results():
    resolver = resolver_stub()
    with patch("trusthub.vault.local_onnx_names._infer", return_value=[(0, [], None)]):
        with patch("trusthub.vault.local_onnx_names._refine", return_value={(0, 1, "PERSON"), (1, 99, "ORG")}):
            with pytest.raises(VaultResolverError):
                resolver.find("test")


def test_opt_in_valid_offsets():
    resolver = resolver_stub()
    with patch("trusthub.vault.local_onnx_names._infer", return_value=[(0, [], None)]):
        with patch("trusthub.vault.local_onnx_names._refine", return_value={(0, 3, "PERSON")}):
            found = list(resolver.find("Ada"))
    assert [(f.start,f.end,f.kind) for f in found] == [(0,3,"PERSON")]
    assert resolver.classify_fields(["$.name"]) == {}
