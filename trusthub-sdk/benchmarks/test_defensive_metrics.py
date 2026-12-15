"""Regression tests for defensive qualification metrics; no model files needed."""
import pytest

from lab_defensive_metrics import _run, redaction_metrics, _lost_protected_chars
from trusthub.vault import PatternResolver
from trusthub.vault.resolvers import Finding


class Fixed:
    name = "synthetic-test"
    def __init__(self, values):
        self.values = values

    def find(self, text):
        result = []
        for value in self.values:
            start = 0
            while (pos := text.find(value, start)) != -1:
                result.append(Finding(pos, pos + len(value), "PERSON", self.name))
                start = pos + len(value)
        return result

    def classify_fields(self, paths):
        return {}


def score(text, values, hidden):
    doc = {"text": text, "sensitive": [{"value": x, "kind": "PERSON"} for x in values]}
    result = _run(text, Fixed(hidden), PatternResolver(patterns=()))
    return doc, redaction_metrics(doc, text, result["output"], result["vault"])


def test_complete_redaction_and_ordinary_text():
    _, row = score("Ada Vale arrived.", ["Ada Vale"], ["Ada Vale"])
    assert row["official_hidden"] == row["fully_hidden_values"] == 1
    assert row["extra_values"] == row["extra_nonspace_chars"] == 0
    assert row["sensitive_chars_hidden"] == row["sensitive_chars_total"] == 7


def test_partial_redaction_not_complete():
    _, row = score("Ada Vale arrived.", ["Ada Vale"], ["Ada"])
    assert row["official_hidden"] == 1
    assert row["fully_hidden_values"] == 0
    assert row["sensitive_chars_hidden"] == 3


def test_ordinary_characters_in_same_span_are_counted():
    _, row = score("Ada Vale arrived.", ["Ada Vale"], ["Ada Vale arrived"])
    assert row["official_hidden"] == row["fully_hidden_values"] == 1
    assert row["extra_values"] == 0
    assert row["extra_nonspace_chars"] == 7


def test_repeated_value():
    _, row = score("Ada Vale met Ada Vale.", ["Ada Vale"], ["Ada Vale"])
    assert row["fully_hidden_values"] == 1
    assert row["sensitive_chars_hidden"] == row["sensitive_chars_total"] == 14


def test_clean_document_control():
    _, row = score("Routine note.", [], ["Routine"])
    assert row["official_total"] == row["fully_hidden_values"] == 0
    assert row["extra_values"] == 1
    assert row["extra_nonspace_chars"] == 7


def test_missing_annotation_fails():
    with pytest.raises(ValueError, match="absent"):
        score("Routine note.", ["Ada Vale"], [])


def test_character_retention_uses_original_offsets():
    text = "Ada Vale arrived."
    doc, row = score(text, ["Ada Vale"], ["Ada Vale"])
    extended = "Note: " + text
    _, next_row = score(extended, ["Ada Vale"], ["Ada"])
    assert _lost_protected_chars(doc, text, row["_redaction_mask"], extended,
                                 next_row["_redaction_mask"], len("Note: ")) == 4
