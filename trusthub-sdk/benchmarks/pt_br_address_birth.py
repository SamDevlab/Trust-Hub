"""Experimental extension for context-labelled Brazilian postal addresses and DOB.

Uses bounded grammatical shapes; not a postal validator. The reused 20-document
corpus informed the hypothesis and must not be treated as held-out evidence.
"""
import re
from datetime import date

from pt_br_structured_context import PortugueseStructuredContext
from trusthub.vault.resolvers import Finding

MONTHS = {name: i for i, name in enumerate(
    "janeiro fevereiro março abril maio junho julho agosto setembro outubro novembro dezembro".split(), 1
)}
MONTHS["marco"] = 3
MONTH = "|".join(MONTHS)
DOB = re.compile(
    r"(?i)\b(?:nascid[oa](?:[ \t]+em)?|nascimento|data[ \t]+de[ \t]+nascimento)\b"
    r"[ \t]*[:=]?[ \t]*(?P<value>(?P<day>[0-9]{1,2})"
    r"(?:/(?P<num_month>[0-9]{1,2})/|[ \t]+de[ \t]+(?P<word_month>"+MONTH+r")[ \t]+de[ \t]+)"
    r"(?P<year>[0-9]{4}))(?![\w/])"
)
# A street and house number are required; optional unit, neighborhood and CEP
# are syntactically bounded and cannot span sentences or newlines.
WORD = r"[^\W\d_][\w'’-]{0,35}"
ADDRESS = re.compile(
    r"(?i)\b(?:endere[çc]o(?:[ \t]+(?:atual|residencial))?(?:[ \t]+para)?|"
    r"im[oó]vel[ \t]+atual|resid[eê]ncia|domic[ií]lio)\b[ \t]*[:=]?[ \t]*"
    r"(?P<value>(?:rua|avenida|av\.|travessa|alameda|pra[çc]a|estrada|rodovia)"
    r"[ \t]+"+WORD+r"(?:[ \t]+"+WORD+r"){0,7},[ \t]*(?:n[º°o]\.?[ \t]*)?[0-9]{1,6}(?![0-9])"
    r"(?:,[ \t]*(?:ap(?:to)?\.?|apartamento|bloco|casa|unidade|lote)[ \t]+[0-9A-Z]{1,8})?"
    r"(?:,[ \t]*(?:bairro[ \t]+)?(?:vila|jardim|centro|parque|bairro)[ \t]+"+WORD+
    r"(?:[ \t]+"+WORD+r"){0,5})?"
    r"(?:,[ \t]*CEP[ \t]*[:=]?[ \t]*[0-9]{5}-?[0-9]{3}(?![0-9]))?)"
)


class PortugueseAddressBirth(PortugueseStructuredContext):
    name = "lab-pt-br-address-birth"

    def find(self, text):
        yield from super().find(text)
        for match in DOB.finditer(text):
            month = int(match["num_month"]) if match["num_month"] else MONTHS[match["word_month"].lower()]
            try:
                date(int(match["year"]), month, int(match["day"]))
            except ValueError:
                continue
            yield Finding(*match.span("value"), "DOB", "pt-br-birth-date")
        for match in ADDRESS.finditer(text):
            yield Finding(*match.span("value"), "ADDRESS", "pt-br-private-address")
