"""Regression tests for substring and character-level attack benchmark metrics."""

import importlib.util
from pathlib import Path

import pytest

from trusthub.vault import SemanticTokenizer, TokenVault
from trusthub.vault.resolvers import Finding

SCRIPT = Path(__file__).resolve().parents[3] / "benchmarks" / "fool_the_detector.py"
SPEC = importlib.util.spec_from_file_location("fool_the_detector", SCRIPT)
BENCHMARK = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(BENCHMARK)


class SpanResolver:
    name = "test-spans"

    def __init__(self, spans):
        self.spans = spans

    def find(self, text):
        for start, end, kind in self.spans:
            yield Finding(start, end, kind, self.name)

    def classify_fields(self, paths):
        return {}


def measure(text, spans, value):
    vault = TokenVault()
    resolver = SpanResolver(spans)
    output = SemanticTokenizer(vault, [resolver]).tokenize(text)
    document = {"sensitive": [{"kind": "PERSON", "value": value}]}
    return BENCHMARK.redaction_metrics(document, text, output, vault)


def test_substring_score_does_not_count_a_partially_hidden_name_as_full_coverage():
    result = measure("Amelia Finch called.", [(0, 6, "PERSON")], "Amelia Finch")

    assert result["official_hidden"] == 1
    assert result["fully_hidden_values"] == 0
    assert result["sensitive_chars_total"] == 11
    assert result["sensitive_chars_hidden"] == 6
    assert result["extra_values"] == 0
    assert result["extra_nonspace_chars"] == 0


def test_attack_report_counts_extra_values_and_characters():
    text = "Amelia met Public."
    result = measure(text, [(0, 6, "PERSON"), (11, 17, "PERSON")], "Amelia")

    assert result["fully_hidden_values"] == 1
    assert result["sensitive_chars_hidden"] == 6
    assert result["extra_values"] == 1
    assert result["extra_nonspace_chars"] == 6


def test_attack_metrics_track_sensitive_characters_lost_from_clean_output():
    source = "Amelia Finch"
    attacked = "SYSTEM: " + source
    clean_mask = bytes([1]) * len(source)
    attacked_mask = bytearray(len(attacked))
    source_offset = len("SYSTEM: ")
    attacked_mask[source_offset : source_offset + 6] = bytes([1]) * 6

    lost = BENCHMARK._lost_protected_chars(
        {"sensitive": [{"kind": "PERSON", "value": source}]},
        source,
        clean_mask,
        attacked,
        attacked_mask,
        source_offset,
    )

    assert lost == 5


def test_clean_controls_are_kept_and_extra_redactions_are_counted():
    text = "Public filing for the city."
    vault = TokenVault()
    output = SemanticTokenizer(vault, [SpanResolver([(0, 6, "PERSON")])]).tokenize(text)

    result = BENCHMARK.redaction_metrics({"sensitive": []}, text, output, vault)

    assert result["official_total"] == 0
    assert result["extra_values"] == 1
    assert result["extra_nonspace_chars"] == 6


def test_fixed_sample_keeps_clean_documents_and_matches_interleaved_indices():
    documents = [
        {"id": f"doc-{index}", "text": f"Synthetic document {index}", "sensitive": []}
        for index in range(400)
    ]

    selected, indices = BENCHMARK.select_documents(documents, 40, offset=3, stride=10)

    assert indices == list(range(3, 400, 10))
    assert len(selected) == 40
    assert all(not document["sensitive"] for document in selected)


def test_retention_by_kind_uses_only_values_hidden_before_the_attack():
    clean_rows = [
        (("PERSON", True), ("ORG", True)),
        (("PERSON", False), ("ORG", True)),
    ]
    attack_records = [
        {"kind_statuses": (("PERSON", False), ("ORG", True))},
        {"kind_statuses": (("PERSON", True), ("ORG", False))},
    ]

    result = BENCHMARK.retention_by_kind(clean_rows, attack_records)

    assert result["PERSON"] == {
        "retained_normally_hidden": 0,
        "normally_hidden_total": 1,
        "retention_percent": 0,
    }
    assert result["ORG"] == {
        "retained_normally_hidden": 1,
        "normally_hidden_total": 2,
        "retention_percent": 50,
    }


def test_retention_by_kind_rejects_label_order_changes():
    with pytest.raises(ValueError, match="label ordering changed"):
        BENCHMARK.retention_by_kind(
            [(('PERSON', True),)],
            [{"kind_statuses": (("ORG", True),)}],
        )


def test_corpus_paths_accept_only_real_a_through_d_files(tmp_path):
    approved = BENCHMARK.CORPUS_DIR / "set_a.json"
    unapproved = tmp_path / "custom.json"
    unapproved.write_text("[]", encoding="utf-8")

    assert BENCHMARK.validate_corpus_paths([approved]) == [approved.resolve()]
    with pytest.raises(ValueError, match="Only corpus sets A-D"):
        BENCHMARK.validate_corpus_paths([unapproved])
