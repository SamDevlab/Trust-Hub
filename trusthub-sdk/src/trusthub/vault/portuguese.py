"""Opt-in structured Brazilian Portuguese resolver.

Recognizes explicitly labelled contact details, birth dates, private
financial amounts and bounded address shapes. This is not a language
classifier, postal validator, phone assignment validator or name detector.
Use it alongside the ordinary resolvers; no SDK defaults are changed.
"""
import re
from collections.abc import Iterable, Mapping, Sequence
from datetime import date

from trusthub.vault.resolvers import Finding

_PHONE_VALUE = (
    r"(?P<value>(?:\+55[ \t]*)?(?:\([0-9]{2}\)|[0-9]{2})"
    r"[ \t]*[0-9]{4,5}[- ][0-9]{4})(?![0-9-])"
)
_PHONE_LABEL = r"(?i)\b(?:telefone|celular|whatsapp|fone|contato telef[oô]nico)\b"
_PHONE = re.compile(
    _PHONE_LABEL + r"[ \t]*(?:(?:para|de|n[úu]mero|é)[ \t]+)?[:=]?[ \t]*" + _PHONE_VALUE
)
_CONTACT = re.compile(
    r"(?i)\b(?:telefone|celular|whatsapp|fone|contato[ \t]+telef[oô]nico)"
    r"[ \t]+(?:informad[oa]|cadastrad[oa]|registrad[oa]|declarad[oa])"
    r"(?:[ \t]+(?:é|e|foi))?[ \t]*[:=]?[ \t]*" + _PHONE_VALUE
)
_AMOUNT = re.compile(
    r"(?i)\b(?:sal[aá]rio|remunera[çc][ãa]o|desconto|indeniza[çc][ãa]o|"
    r"reembolso|devolu[çc][ãa]o|d[ií]vida|saldo devedor|"
    r"or[çc]amento particular|acordo confidencial)\b"
    r"[^.!?;\n\r$]{0,48}?"
    r"(?P<value>R\$[ \t]*(?:[0-9]{1,3}(?:\.[0-9]{3})+|[0-9]+),[0-9]{2})"
    r"(?![0-9]|[.,][0-9])"
)
_MONTHS = {
    name: i for i, name in enumerate(
        "janeiro fevereiro março abril maio junho julho agosto setembro outubro novembro dezembro".split(), 1
    )
}
_MONTHS["marco"] = 3
_DATE_VALUE = (
    r"(?P<value>(?P<day>[0-9]{1,2})"
    r"(?:/(?P<num_month>[0-9]{1,2})/|[ \t]+de[ \t]+(?P<word_month>"
    + "|".join(_MONTHS) + r")[ \t]+de[ \t]+)"
    r"(?P<year>[0-9]{4}))(?![\w/])"
)
_DOB = re.compile(
    r"(?i)\b(?:nascid[oa](?:[ \t]+em)?|nascimento|data[ \t]+de[ \t]+nascimento)\b"
    r"[ \t]*[:=]?[ \t]*" + _DATE_VALUE
)
_BORN = re.compile(
    r"(?i)\b(?:nasceu[ \t]+em|data[ \t]+de[ \t]+nascimento[ \t]+(?:é|e))"
    r"[ \t]*[:=]?[ \t]*" + _DATE_VALUE
)
_WORD = r"[^\W\d_][\w'’-]{0,35}"
_ADDRESS_VALUE = (
    r"(?P<value>(?:rua|avenida|av\.|travessa|alameda|pra[çc]a|estrada|rodovia)"
    r"[ \t]+" + _WORD + r"(?:[ \t]+" + _WORD
    + r"){0,7},[ \t]*(?:n[º°o]\.?[ \t]*)?[0-9]{1,6}(?![0-9])"
    r"(?:,[ \t]*(?:ap(?:to)?\.?|apartamento|bloco|casa|unidade|lote)[ \t]+[0-9A-Z]{1,8})?"
    r"(?:,[ \t]*(?:bairro[ \t]+)?(?:vila|jardim|centro|parque|bairro)[ \t]+"
    + _WORD + r"(?:[ \t]+" + _WORD + r"){0,5})?"
    r"(?:,[ \t]*CEP[ \t]*[:=]?[ \t]*[0-9]{5}-?[0-9]{3}(?![0-9]))?)"
)
_ADDRESS = re.compile(
    r"(?i)\b(?:endere[çc]o(?:[ \t]+(?:atual|residencial))?(?:[ \t]+para)?|"
    r"im[oó]vel[ \t]+atual|resid[eê]ncia|domic[ií]lio)\b[ \t]*[:=]?[ \t]*"
    + _ADDRESS_VALUE
)
_DELIVERY = re.compile(
    r"(?i)\bendere[çc]o(?:[ \t]+(?:atual|residencial))?"
    r"[ \t]+(?:para[ \t]+entrega|de[ \t]+entrega)"
    r"(?:[ \t]+(?:é|e))?[ \t]*[:=]?[ \t]*" + _ADDRESS_VALUE
)


def _valid_birth_date(match: re.Match[str]) -> bool:
    month = int(match["num_month"]) if match["num_month"] else _MONTHS[match["word_month"].lower()]
    try:
        date(int(match["year"]), month, int(match["day"]))
    except ValueError:
        return False
    return True


class PortugueseStructuredResolver:
    """Explicitly enabled pt-BR context rules; findings preserve source offsets."""

    name = "pt-br-structured"
    _rules = (
        ("PHONE", "pt-br-contact-phone", _PHONE),
        ("AMOUNT", "pt-br-private-amount", _AMOUNT),
        ("DOB", "pt-br-birth-date", _DOB),
        ("ADDRESS", "pt-br-private-address", _ADDRESS),
        ("DOB", "pt-br-birth-date", _BORN),
        ("ADDRESS", "pt-br-private-address", _DELIVERY),
        ("PHONE", "pt-br-contact-phone", _CONTACT),
    )

    def find(self, text: str) -> Iterable[Finding]:
        seen: set[Finding] = set()
        for kind, rule, pattern in self._rules:
            for match in pattern.finditer(text):
                if kind == "DOB" and not _valid_birth_date(match):
                    continue
                finding = Finding(*match.span("value"), kind, rule)
                seen.add(finding)
        yield from sorted(seen, key=lambda f: (f.start, f.end, f.kind, f.rule))

    def classify_fields(self, paths: Sequence[str]) -> Mapping[str, str]:
        return {}
