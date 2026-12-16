"""Additive contact-label extension, derived from development failure analysis.

No changes to default SDK behavior; no attack-specific conditions. The
existing contact rule deliberately accepts placeholder DDDs.
"""
import re

from pt_br_structured_context import PHONE
from pt_context_recovery import PortugueseContextRecovery, probes as prior_probes
from trusthub.vault.resolvers import Finding

CONTACT = re.compile(
    r"(?i)\b(?:telefone|celular|whatsapp|fone|contato[ \t]+telef[oô]nico)"
    r"[ \t]+(?:informad[oa]|cadastrad[oa]|registrad[oa]|declarad[oa])"
    r"(?:[ \t]+(?:é|e|foi))?[ \t]*[:=]?[ \t]*"
    + "(?P<value>" + PHONE.pattern.split("(?P<value>",1)[1]
)


class PortugueseContactRecovery(PortugueseContextRecovery):
    name = "lab-pt-br-contact-recovery"

    def find(self, text):
        old=list(super().find(text))
        yield from old
        seen={(f.start,f.end,f.kind) for f in old}
        for match in CONTACT.finditer(text):
            a,b=match.span("value")
            if (a,b,"PHONE") not in seen:
                yield Finding(a,b,"PHONE","pt-br-contact-phone")


def probes():
    prior_probes()
    resolver=PortugueseContactRecovery()
    for text,value in (
        ("Telefone cadastrado: (00) 11111-1111.","(00) 11111-1111"),
        ("O contato telefônico registrado é +55 (00) 1111-1111.","+55 (00) 1111-1111"),
        ("Celular declarado foi (00) 22222-2222.","(00) 22222-2222"),
    ):
        assert any(f.kind=="PHONE" and text[f.start:f.end]==value for f in resolver.find(text))
    for text in (
        "Código cadastrado: (00) 11111-1111.",
        "Telefone cadastrado\n(00) 11111-1111.",
        "Telefone registrado: (00) 11111-11111.",
        "Telefone informado: 123.",
    ):
        assert not list(resolver.find(text)),text
    print("CP280 additional seven contact probes passed",flush=True)
