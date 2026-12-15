"""Regression coverage for exact identifier punctuation in overlapping findings."""

import random

import pytest

from trusthub.vault import SemanticTokenizer, TokenVault
from trusthub.vault.resolvers import Finding
from trusthub.vault.tokenizer import _without_overlaps
from trusthub.vault.tokens import TOKEN


def mask(text, findings):
    result = set()
    end = 0
    for finding in findings:
        assert end <= finding.start < finding.end <= len(text)
        result.update(range(finding.start, finding.end))
        end = finding.end
    return result


class Replay:
    name = "test-replay"

    def __init__(self, findings):
        self.findings = findings

    def find(self, text):
        return self.findings

    def classify_fields(self, paths):
        return {}


@pytest.mark.parametrize(
    "value,kind,rule,cut",
    [
        ("a.b@example.org", "EMAIL", "email", 1),
        ("192.0.2.12", "IP", "ipv4", 3),
        ("000-00-0000", "SSN", "ssn", 3),
        ("+00 0000-0000", "PHONE", "phone-international", 1),
    ],
)
def test_exact_identifier_covered_and_round_trips(value, kind, rule, cut):
    prefix = "A long administrative notice for "
    text = prefix + value + "."
    a = len(prefix)
    findings = [
        Finding(0, a + cut, "PERSON", "synthetic"),
        Finding(a, a + len(value), kind, rule),
    ]
    covered = mask(text, _without_overlaps(text, findings, []))
    assert set(range(a, a + len(value))) <= covered
    assert len(text) - 1 not in covered
    vault = TokenVault()
    output = SemanticTokenizer(vault, [Replay(findings)]).tokenize(text)
    assert TOKEN.sub(lambda m: vault.value_of(m.group()) or m.group(), output) == text
    assert value not in TOKEN.sub(" ", output)


def test_model_punctuation_still_trimmed():
    text = "A long notice for a.b@example.org"
    a = text.index("a.b")
    broad = Finding(0, a + 1, "PERSON", "synthetic")
    guessed = Finding(a, len(text), "EMAIL", "model")
    covered = mask(text, _without_overlaps(text, [broad, guessed], []))
    assert a + 1 not in covered


def test_existing_token_reservation_not_overwritten():
    text = "A long notice for a.b@example.org"
    a = text.index("a.b")
    spans = [Finding(0, a + 1, "PERSON", "synthetic"),
             Finding(a, len(text), "EMAIL", "email")]
    covered = mask(text, _without_overlaps(text, spans, [(a, a + 2)]))
    assert not {a, a + 1} & covered
    assert set(range(a + 2, len(text))) <= covered


def test_randomized_exact_coverage():
    rng = random.Random(230232)
    alphabet = "aZ0éç漢\u0301.@-+()/:_ \t,;!"
    for _ in range(5000):
        text = "".join(rng.choice(alphabet) for _ in range(rng.randint(1, 90)))
        findings = []
        expected = set()
        occupied = set()
        for _ in range(rng.randint(0, 20)):
            start = rng.randrange(len(text))
            end = rng.randint(start + 1, len(text))
            kind, rule = rng.choice([
                ("EMAIL", "email"), ("IP", "ipv4"), ("PHONE", "phone"),
                ("PERSON", "model"), ("NUMBER", "any-code"),
            ])
            findings.append(Finding(start, end, kind, rule))
            occupied.update(range(start, end))
            if kind in {"EMAIL", "IP", "PHONE"}:
                expected.update(range(start, end))
        points = sorted(rng.sample(range(len(text) + 1),
                                   min(len(text) + 1, 2 * rng.randrange(4))))
        reserved = list(zip(points[::2], points[1::2]))
        excluded = {i for a, b in reserved for i in range(a, b)}
        kept = _without_overlaps(text, findings, reserved)
        assert kept == _without_overlaps(text, findings, reserved)
        got = mask(text, kept)
        assert expected - excluded <= got <= occupied - excluded
