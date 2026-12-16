"""Invented fixtures for opt-in Portuguese structured rules."""

import pytest

from trusthub.vault import PatternResolver, SemanticTokenizer, TokenVault
from trusthub.vault.portuguese import PortugueseStructuredResolver
from trusthub.vault.resolvers import SensitivityResolver


@pytest.mark.parametrize("text,value,kind", [
    ("O telefone cadastrado é (00) 11111-1111.", "(00) 11111-1111", "PHONE"),
    ("Contato telefônico informado: +55 (00) 2222-2222.", "+55 (00) 2222-2222", "PHONE"),
    ("Celular: (00) 33333-3333.", "(00) 33333-3333", "PHONE"),
    ("A remuneração mensal é R$ 1.234,56.", "R$ 1.234,56", "AMOUNT"),
    ("Reembolso: R$ 42,00.", "R$ 42,00", "AMOUNT"),
    ("Nasceu em 29/02/2000.", "29/02/2000", "DOB"),
    ("Data de nascimento é 7 de março de 1992.", "7 de março de 1992", "DOB"),
    ("Endereço de entrega: Rua das Magnólias, 28.", "Rua das Magnólias, 28", "ADDRESS"),
    ("Domicílio: Travessa Fictícia, 14, unidade 6, CEP 00000-000.",
     "Travessa Fictícia, 14, unidade 6, CEP 00000-000", "ADDRESS"),
    ("Endereço residencial: Av. do Ipê, 9.", "Av. do Ipê, 9", "ADDRESS"),
])
def test_exact_findings_and_roundtrip(text, value, kind):
    resolver = PortugueseStructuredResolver()
    findings = list(resolver.find(text))
    assert len(findings) == 1
    f = findings[0]
    assert f.kind == kind
    assert text[f.start:f.end] == value
    vault = TokenVault()
    output = SemanticTokenizer(vault, [resolver]).tokenize(text)
    assert value not in output
    from trusthub.vault.tokens import TOKEN
    assert TOKEN.sub(lambda m: vault.value_of(m.group()) or m.group(), output) == text
    assert output.startswith(text[:f.start])
    assert output.endswith(text[f.end:])


@pytest.mark.parametrize("text", [
    "O evento ocorrerá na Rua das Magnólias, 28.",
    "Endereço do museu: Rua das Magnólias, 28.",
    "Nasceu em 29/02/2001.",
    "A empresa abriu em 8 de abril de 1992.",
    "Preço público: R$ 1.234,56.",
    "Reembolso: R$ 1.234,567.",
    "Código cadastrado: (00) 11111-1111.",
    "Telefone cadastrado\n(00) 11111-1111.",
    "Telefone informado: (00) 11111-11111.",
    "Telefone informado: 123.",
    "O endereço de entrega é\nRua das Magnólias, 28.",
])
def test_negative_context(text):
    resolver = PortugueseStructuredResolver()
    assert not list(resolver.find(text))
    assert SemanticTokenizer(TokenVault(), [resolver]).tokenize(text) == text


def test_opt_in_and_protocol():
    resolver = PortugueseStructuredResolver()
    assert isinstance(resolver, SensitivityResolver)
    assert resolver.classify_fields(["$.telefone"]) == {}
    text = "A remuneração mensal é R$ 1.234,56."
    assert not any(f.rule.startswith("pt-br-") for f in PatternResolver().find(text))
    assert list(resolver.find(text))


def test_offsets_for_multiple_values():
    text = "🌿 Telefone cadastrado: (00) 11111-1111.\nReembolso: R$ 42,00."
    findings = list(PortugueseStructuredResolver().find(text))
    assert [(f.kind, text[f.start:f.end]) for f in findings] == [
        ("PHONE", "(00) 11111-1111"), ("AMOUNT", "R$ 42,00"),
    ]
    assert len(set(findings)) == len(findings)
