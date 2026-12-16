"""Additive Portuguese contextual variants; experimental, not production rules.

Motivated by the CP277 author-created development examples. Preserve all
prior findings, validate dates, keep the street grammar bounded.
"""
import re
from datetime import date

from pt_br_address_birth import ADDRESS, DOB, MONTHS, PortugueseAddressBirth
from trusthub.vault.resolvers import Finding

# Match explicit private delivery/residential labels, not general venues.
DELIVERY = re.compile(
    r"(?i)\bendere[çc]o(?:[ \t]+(?:atual|residencial))?"
    r"[ \t]+(?:para[ \t]+entrega|de[ \t]+entrega)"
    r"(?:[ \t]+(?:é|e))?[ \t]*[:=]?[ \t]*"
    + "(?P<value>" + ADDRESS.pattern.split("(?P<value>",1)[1]
)
BORN = re.compile(
    r"(?i)\b(?:nasceu[ \t]+em|data[ \t]+de[ \t]+nascimento[ \t]+(?:é|e))"
    r"[ \t]*[:=]?[ \t]*"
    + "(?P<value>" + DOB.pattern.split("(?P<value>",1)[1]
)


class PortugueseContextRecovery(PortugueseAddressBirth):
    name = "lab-pt-br-context-recovery"

    def find(self,text):
        old=list(super().find(text))
        yield from old
        seen={(f.start,f.end,f.kind) for f in old}
        for match in BORN.finditer(text):
            month=int(match["num_month"]) if match["num_month"] else MONTHS[match["word_month"].lower()]
            try:
                date(int(match["year"]),month,int(match["day"]))
            except ValueError:
                continue
            a,b=match.span("value")
            if (a,b,"DOB") not in seen:
                yield Finding(a,b,"DOB","pt-br-birth-date")
        for match in DELIVERY.finditer(text):
            a,b=match.span("value")
            if (a,b,"ADDRESS") not in seen:
                yield Finding(a,b,"ADDRESS","pt-br-private-address")


def probes():
    resolver=PortugueseContextRecovery()
    good=[
        ("O endereço de entrega é Rua das Magnólias, 28.","Rua das Magnólias, 28","ADDRESS"),
        ("Endereço residencial para entrega: Av. do Ipê, 9.","Av. do Ipê, 9","ADDRESS"),
        ("A pessoa nasceu em 8 de abril de 1992.","8 de abril de 1992","DOB"),
        ("Data de nascimento é 29/02/2000.","29/02/2000","DOB"),
    ]
    bad=["O evento ocorrerá na Rua das Magnólias, 28.",
         "A pessoa nasceu em 29/02/2001.",
         "A empresa abriu em 8 de abril de 1992.",
         "Endereço do evento: Rua das Magnólias, 28.",
         "O endereço de entrega é\nRua das Magnólias, 28."]
    for text,value,kind in good:
        assert any(f.kind==kind and text[f.start:f.end]==value for f in resolver.find(text))
    for text in bad:
        assert not list(resolver.find(text)),text
    print("CP280 nine contextual probes passed",flush=True)
