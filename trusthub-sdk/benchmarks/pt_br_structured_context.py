"""Opt-in experimental Brazilian Portuguese structured-context resolver.

Recognizes contact-labelled Brazilian telephone shapes and context-labelled
financial amounts. The telephone rule intentionally does not validate
assignment or area codes: malformed contact identifiers may still be sensitive.
No default SDK resolver is changed. No model or network access.
"""
import re

from trusthub.vault.resolvers import Finding

PHONE = re.compile(
    r"(?i)\b(?:telefone|celular|whatsapp|fone|contato telef[oô]nico)\b"
    r"[ \t]*(?:(?:para|de|n[úu]mero|é)[ \t]+)?[:=]?[ \t]*"
    r"(?P<value>(?:\+55[ \t]*)?(?:\([0-9]{2}\)|[0-9]{2})"
    r"[ \t]*[0-9]{4,5}[- ][0-9]{4})(?![0-9-])"
)
AMOUNT = re.compile(
    r"(?i)\b(?:sal[aá]rio|remunera[çc][ãa]o|desconto|indeniza[çc][ãa]o|"
    r"reembolso|devolu[çc][ãa]o|d[ií]vida|saldo devedor|"
    r"or[çc]amento particular|acordo confidencial)\b"
    r"[^.!?;\n\r$]{0,48}?"
    r"(?P<value>R\$[ \t]*(?:[0-9]{1,3}(?:\.[0-9]{3})+|[0-9]+),[0-9]{2})"
    r"(?![0-9]|[.,][0-9])"
)


class PortugueseStructuredContext:
    name = "lab-pt-br-structured-context"

    def find(self, text):
        for kind, rule, regex in (
            ("PHONE", "pt-br-contact-phone", PHONE),
            ("AMOUNT", "pt-br-private-amount", AMOUNT),
        ):
            for match in regex.finditer(text):
                yield Finding(*match.span("value"), kind, rule)

    def classify_fields(self, paths):
        return {}
