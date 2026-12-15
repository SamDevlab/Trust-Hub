"""Replaces sensitive values with tokens, in text, JSON-like data and XML."""

from __future__ import annotations

import csv
import io
import re
from collections.abc import Iterable, Sequence
from typing import Any
from xml.etree import ElementTree

from trusthub.exceptions import VaultError
from trusthub.vault.resolvers import (
    GENERIC_KINDS,
    NAME_PART,
    FieldNameResolver,
    Finding,
    PatternResolver,
    Phrases,
    SensitivityResolver,
    _fold,
)
from trusthub.vault.tokens import TOKEN, TokenVault

# A value seen once is replaced wherever else it appears as a whole word
_MIN_REPEAT_LENGTH = 4


# Marks nobody sees, between Latin letters and digits, where they have no use but to hide a
# value. Other scripts and emoji need some of them
_UNSEEN = re.compile(
    "(?<=[!-\u024f])[\u00ad\u034f\u061c\u180e\u200b-\u200f\u202a-\u202e\u2060-\u2064\ufeff]+(?=[!-\u024f])"
)


def _short_but_telling(kind: str, value: str) -> bool:
    """A short name or code, such as "Bo" or a PIN. Replacing every "10" would wreck the text."""
    if kind in GENERIC_KINDS or kind == "AMOUNT" or len(value) >= _MIN_REPEAT_LENGTH:
        return False
    return len(value) == 3 if value.isdigit() else len(value) > 1 and value.isalnum()


# Hides too much rather than too little: the real values come back in the answer
DEFAULT_RESOLVERS = (PatternResolver(strict=True), FieldNameResolver())


class SemanticTokenizer:
    """Replaces sensitive values with typed random tokens, the same one for the same value.

    If a resolver fails, so does the call: no partly cleaned text is returned.
    """

    def __init__(
        self,
        vault: TokenVault,
        resolvers: Sequence[SensitivityResolver] | None = None,
    ) -> None:
        self._vault = vault
        self._resolvers = tuple(resolvers) if resolvers is not None else DEFAULT_RESOLVERS
        self._clean_keys: dict[str, str] = {}  # field names seen in the current call

    def tokenize_text(self, text: str) -> str:
        """Return the text with every sensitive value replaced, and without unseen marks."""
        text = _UNSEEN.sub("", text)
        findings = [f for r in self._resolvers for f in r.find(text)]
        findings.extend(self._repeats(text, findings))
        # Tokens already in the text stay as they are
        taken = [m.span() for m in TOKEN.finditer(text) if self._vault.value_of(m.group())]
        pieces, position = [], 0
        for f in _without_overlaps(text, findings, taken):
            pieces += [text[position:f.start], self._vault.token_for(f.kind, text[f.start:f.end])]
            position = f.end
        return "".join(pieces) + text[position:]

    def tokenize(self, data: Any) -> Any:
        """Return a copy of text or JSON-like data with every sensitive value replaced.

        Numbers and booleans in a sensitive field become token strings.
        """
        if isinstance(data, str):
            return self.tokenize_text(data)
        try:
            kinds = self._classify(sorted(set(self._paths(data, "$"))))
            # Marked fields first, so their values are also caught in free text before them
            self._learn(data, "$", kinds)
            return self._replace(data, "$", kinds)
        finally:
            self._clean_keys.clear()  # a field name can hold data too, so keep none of it

    def tokenize_csv(self, text: str) -> str:
        """Return a CSV table with sensitive values replaced. The first row holds the names.

        A column with a sensitive name is hidden whole. Other cells are checked as text.
        """
        first_line = text.lstrip("\ufeff").split("\n", 1)[0]
        delimiter = max(",;\t|", key=first_line.count)
        try:
            rows = list(csv.reader(io.StringIO(text.lstrip("\ufeff")), delimiter=delimiter, strict=True))
        except csv.Error:
            raise VaultError("The CSV could not be read") from None
        if not rows:
            return text
        # A dot in a column name would look like a path
        paths = [f"$[*].{self.tokenize_text(h).replace('.', ' ').strip()}" for h in rows[0]]
        kinds = self._classify(sorted(set(paths)))
        columns = [kinds.get(p) for p in paths]
        for row in rows[1:]:
            for kind, cell in zip(columns, row):
                if kind and cell.strip():
                    self._vault.token_for(kind, cell.strip())
        clean = [[self.tokenize_text(h) for h in rows[0]]]
        for row in rows[1:]:
            wide = columns + [None] * (len(row) - len(columns))
            clean.append([
                self._vault.token_for(kind, cell.strip()) if kind and cell.strip()
                else self.tokenize_text(cell)
                for kind, cell in zip(wide, row)
            ])
        out = io.StringIO()
        csv.writer(out, delimiter=delimiter, lineterminator="\n").writerows(clean)
        return out.getvalue()

    def tokenize_xml(self, xml: str) -> str:
        """Return an XML document with sensitive text and attributes replaced."""
        if re.search(r"<!(?:DOCTYPE|ENTITY)", xml, re.IGNORECASE):
            raise VaultError("XML with a DOCTYPE or entity definitions is not accepted")
        try:
            root = ElementTree.fromstring(xml)
        except ElementTree.ParseError:
            # The parser's own message can quote the document
            raise VaultError("The XML could not be read") from None

        fields: list[tuple[str, str, Any, str | None]] = []  # path, value, element, attribute

        def walk(element: ElementTree.Element, path: str) -> None:
            path = f"{path}/{element.tag.rpartition('}')[2]}"
            if element.text and element.text.strip():
                fields.append((path, element.text, element, None))
            for name, value in element.attrib.items():
                fields.append((f"{path}/@{name.rpartition('}')[2]}", value, element, name))
            for child in element:
                walk(child, path)
                if child.tail and child.tail.strip():
                    fields.append((path, child.tail, child, ""))

        walk(root, "")
        kinds = self._classify(sorted({f[0] for f in fields}))
        for path, value, _, _ in fields:
            if path in kinds:
                self._vault.token_for(kinds[path], value.strip())
        for path, value, element, attribute in fields:
            if path in kinds:
                clean = self._vault.token_for(kinds[path], value.strip())
                new = value.replace(value.strip(), clean)
            else:
                new = self.tokenize_text(value)
            if attribute is None:
                element.text = new
            elif attribute == "":
                element.tail = new
            else:
                element.set(attribute, new)
        # The reader has already dropped comments, so nothing hides in them
        return ElementTree.tostring(root, encoding="unicode")

    # ── Helpers ──

    def _classify(self, paths: list[str]) -> dict[str, str]:
        kinds: dict[str, str] = {}
        for resolver in self._resolvers:
            for path, kind in resolver.classify_fields(paths).items():
                kinds.setdefault(path, kind)
        return kinds

    def _child(self, path: str, key: Any) -> str:
        # Keys can hold data too, for example a record keyed by e-mail address. The
        # cleaned key is used in the path, because paths may go to an outside service.
        return f"{path}.{self._key(str(key))}"

    def _key(self, key: str) -> str:
        clean = self._clean_keys.get(key)
        if clean is None:
            clean = self._clean_keys[key] = self.tokenize_text(key)
        return clean

    def _paths(self, data: Any, path: str) -> Iterable[str]:
        if isinstance(data, dict):
            for key, value in data.items():
                yield from self._paths(value, self._child(path, key))
        elif isinstance(data, (list, tuple)):
            for value in data:
                yield from self._paths(value, f"{path}[*]")
        else:
            yield path

    def _learn(self, data: Any, path: str, kinds: dict[str, str]) -> None:
        if isinstance(data, dict):
            for key, value in data.items():
                self._learn(value, self._child(path, key), kinds)
        elif isinstance(data, (list, tuple)):
            for value in data:
                self._learn(value, f"{path}[*]", kinds)
        elif path in kinds and data not in (None, ""):
            self._vault.token_for(kinds[path], str(data))

    def _replace(self, data: Any, path: str, kinds: dict[str, str]) -> Any:
        if isinstance(data, dict):
            return {
                self._key(key) if isinstance(key, str) else key:
                self._replace(value, self._child(path, key), kinds)
                for key, value in data.items()
            }
        if isinstance(data, (list, tuple)):
            return [self._replace(value, f"{path}[*]", kinds) for value in data]
        if data is None or data == "":
            return data
        if path in kinds:
            return self._vault.token_for(kinds[path], str(data))
        if isinstance(data, str):
            return self.tokenize_text(data)
        if isinstance(data, (bool, int, float)):
            clean = self.tokenize_text(str(data))
            return data if clean == str(data) else clean
        raise VaultError(f"Cannot check a value of type {type(data).__name__}")

    def _repeats(self, text: str, findings: list[Finding]) -> Iterable[Finding]:
        """Find values seen before, and parts of a person's name used alone."""
        values = [(f.kind, text[f.start:f.end]) for f in findings] + self._vault.known_values()
        values.sort(key=lambda v: v[0] not in GENERIC_KINDS)  # a known type wins, so it comes last
        kinds = {_fold(v): k for k, v in values if len(v) >= _MIN_REPEAT_LENGTH}
        for start, end, value in Phrases(kinds).find(text):
            yield Finding(start, end, kinds[value], "seen-before")
        short = {v: k for k, v in values if _short_but_telling(k, v)}
        for start, end, _ in Phrases(short).find(text):
            if kind := short.get(text[start:end]):  # "Bo" but not "bo", which may be a word
                yield Finding(start, end, kind, "seen-before")
        for value in {v for k, v in values if k == "SECRET" and len(v) >= _MIN_REPEAT_LENGTH}:
            at = text.find(value)
            while at != -1:  # also in the middle of a word, as in "login -phunter2"
                yield Finding(at, at + len(value), "SECRET", "seen-before")
                at = text.find(value, at + len(value))
        parts = {
            part for kind, value in values if kind == "PERSON" and " " in value.strip()
            for part in NAME_PART.findall(value)
        }
        for start, end, _ in Phrases(parts).find(text):
            # "Bell" may be the person; "bell" is more likely just a word
            if text[start].isupper():
                yield Finding(start, end, "PERSON", "seen-before")


def _without_overlaps(
    text: str, findings: list[Finding], taken: list[tuple[int, int]]
) -> list[Finding]:
    """Resolve overlaps and return the findings in text order.

    Known types win over strict mode's NUMBER and DATE, then the longest finding wins.
    When two findings partly overlap, the rest of the other one is still replaced, so an
    overlap never leaves part of a value in the clear.
    """
    # Exact identifier patterns vouch for punctuation within their spans.
    # Keep the original finding priority, but do not discard those marks
    # when an overlapping finding splits the value into pieces.
    exact_rules = {
        ("EMAIL", "email"),
        ("PHONE", "phone"),
        ("PHONE", "phone-international"),
        ("IP", "ipv4"),
        ("IP", "ipv6"),
        ("GOVID", "cpf"),
        ("CARD", "card-number"),
        ("IBAN", "iban"),
        ("SSN", "ssn"),
    }
    exact: bytearray | None = None
    for f in findings:
        if (f.kind, f.rule) in exact_rules:
            if exact is None:
                exact = bytearray(len(text))
            exact[f.start:f.end] = b"\1" * (f.end - f.start)
    covered = bytearray(len(text))
    for start, end in taken:
        covered[start:end] = b"\1" * (end - start)
    kept: list[Finding] = []
    for f in sorted(findings, key=lambda f: (f.kind in GENERIC_KINDS, f.start - f.end, f.start)):
        start = covered.find(0, f.start, f.end)
        while start != -1:
            end = covered.find(1, start, f.end)
            end = f.end if end == -1 else end
            covered[start:end] = b"\1" * (end - start)
            if (start, end) != (f.start, f.end):  # leave the marks between two values
                while start < end and not (text[start].isalnum() or (exact is not None and exact[start])):
                    start += 1
                while end > start and not (text[end - 1].isalnum() or (exact is not None and exact[end - 1])):
                    end -= 1
            if start < end:
                kept.append(Finding(start, end, f.kind, f.rule))
            start = covered.find(0, max(end, start), f.end)
    return sorted(kept, key=lambda f: f.start)
