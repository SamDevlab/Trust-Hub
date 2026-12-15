"""CP233: bounded diagnostic of Portuguese address and DOB extension."""
from unittest.mock import patch

import pt_br_structured_context_eval as prior
from pt_br_address_birth import PortugueseAddressBirth


def regression():
    prior.self_test()
    resolver=PortugueseAddressBirth()
    positives=(
        ("Data de nascimento: 29 de fevereiro de 2000.", "DOB", "29 de fevereiro de 2000"),
        ("Nascida em 01/12/1988.", "DOB", "01/12/1988"),
        ("Nascimento: 3 de abril de 1995.", "DOB", "3 de abril de 1995"),
        ("Endereço residencial: Avenida das Flores, 32, apartamento 4, Jardim Azul, CEP 00000-000.", "ADDRESS", "Avenida das Flores, 32, apartamento 4, Jardim Azul, CEP 00000-000"),
        ("Domicílio: Rua Nova, 21.", "ADDRESS", "Rua Nova, 21"),
        ("Imóvel atual: Travessa do Sol, 18, bloco C.", "ADDRESS", "Travessa do Sol, 18, bloco C"),
    )
    negatives=(
        "Reunião: 29/02/2000.",
        "Nascimento: 29 de fevereiro de 1900.",
        "Nascimento: 31/04/2001.",
        "Nascimento: 12/13/2001.",
        "Local de evento: Avenida das Flores, 32.",
        "Endereço: Rua Nova, sem número.",
        "Endereço: Rua Nova, 1234567.",
        "Nascimento: 01/01/2001/2.",
    )
    for text,kind,value in positives:
        assert [(f.kind,text[f.start:f.end]) for f in resolver.find(text)]==[(kind,value)],text
    for text in negatives:
        assert not list(resolver.find(text)),text
    print("CP233: 14 address and birth-date probes passed",flush=True)


if __name__=="__main__":
    regression()
    with patch.object(prior,"PortugueseStructuredContext",PortugueseAddressBirth), \
         patch.object(prior,"ADDED_EXACT",prior.ADDED_EXACT | {
             ("DOB","pt-br-birth-date"),("ADDRESS","pt-br-private-address")
         }):
        prior.main()
