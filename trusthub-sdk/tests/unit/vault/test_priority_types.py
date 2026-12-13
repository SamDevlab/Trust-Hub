"""The types enterprises worry about most: SSN, card, passport, bank, birth date, customer,
vendor and legal. All values are invented."""

import csv
import io
import time

import pytest

from trusthub.vault import (
    FieldNameResolver,
    KnownValuesResolver,
    PatternResolver,
    SemanticTokenizer,
    TokenVault,
)
from trusthub.vault.tokens import TOKEN


def visible(text, *resolvers, method="tokenize_text"):
    vault = TokenVault()
    clean = getattr(SemanticTokenizer(vault, resolvers or None), method)(text)
    if method == "tokenize_text":
        assert TOKEN.sub(lambda m: vault.value_of(m.group()) or m.group(), clean) == text
    return TOKEN.sub(" ", clean)


@pytest.mark.parametrize("value", ["529.982.247-25", "012.345.678-90"])
def test_basic_mode_hides_formatted_cpf(value):
    text = f"Cliente {value} ligou hoje."
    resolver = PatternResolver(strict=False)
    findings = [f for f in resolver.find(text) if f.rule == "cpf"]
    assert [(text[f.start:f.end], f.kind) for f in findings] == [(value, "GOVID")]
    assert visible(text, resolver) == "Cliente   ligou hoje."


@pytest.mark.parametrize("value", [
    "529.982.247-24", "123.456.789-00", "111.111.111-11",
    "222.222.222-22", "000.000.000-00", "100.200.300-40",
    "0529.982.247-25", "529.982.247-250",
    "X529.982.247-25", "529.982.247-25X",
    "529.982.247-25.1", "529.982.247-25-1",
])
def test_basic_mode_does_not_guess_cpf(value):
    text = f"Registro {value}."
    resolver = PatternResolver(strict=False)
    assert not any(f.rule == "cpf" for f in resolver.find(text))
    assert visible(text, resolver) == text


def test_basic_mode_keeps_labelled_cpf_detection():
    text = "CPF: 529.982.247-24"
    assert "529.982.247-24" not in visible(text, PatternResolver(strict=False))


@pytest.mark.parametrize("value, text", [
    ("219-09-9999", "ssn 219-09-9999"),
    ("9999", "last four of her SSN are 9999"),
    ("9999", "SSN ending in 9999"),
    ("9999", "on file: XXX-XX-9999"),
    ("4111 1111 1111 1111", "pay with 4111 1111 1111 1111"),
    ("4111 1111 1111 1112", "card number 4111 1111 1111 1112 was declined"),  # mistyped
    ("737", "cvv 737"),
    ("09/29", "4111 1111 1111 1111 09/29"),
    ("09/2029", "expires 09/2029"),
    ("X4412907", "passport no. X4412907"),
    ("C01X00T47", "Reisepassnummer: C01X00T47"),
    ("D12345678", "driver license D12345678"),
    ("021000021", "ABA 021000021"),
    ("000123456789", "wire to 000123456789"),
    ("DEUTDEFF500", "SWIFT: DEUTDEFF500"),
    ("20-45-63", "sort code 20-45-63"),
    ("14 March 1962", "born 14 March 1962"),
    ("04/11/2016", "her son Teo (04/11/2016) lives with her"),
    ("12.01.1966", "geb. 12.01.1966"),
    ("C-20418", "customer number C-20418"),
    ("100482", "vendor no 100482"),
    ("Halden Marine Supply LLC", "the invoice from Halden Marine Supply LLC is late"),
    ("Brightwell", "Counsel for Brightwell & Osei LLP wrote back"),
    ("Dana Whitlow", "Whitcomb Corp. v. Dana Whitlow"),
    ("2:26-cv-01873", "as filed in 2:26-cv-01873 last week"),
    ("$1,250,000", "the parties agreed to a settlement of $1,250,000"),
])
def test_default_patterns(value, text):
    assert value not in visible(text)


@pytest.mark.parametrize("value, text", [
    ("219099999", "hers is 219099999 I think"),
    ("2 1 9 0 9 9 9 9 9", "it is 2 1 9 0 9 9 9 9 9"),
    ("X4412907", "X4412907, issued in Boston"),
    ("1962-03-14", "1962-03-14 per the form"),
    ("000123456789", "use 000123456789 instead"),
    ("March 14, 1962", "March 14, 1962, as she told us"),
])
def test_strict_mode_needs_no_label(value, text):
    assert value not in visible(text, PatternResolver(strict=True))


@pytest.mark.parametrize("value, text", [
    ("284", "card on file >> 4111 1111 1111 1111 >> 284"),
    ("07/29", "my card 4111 1111 1111 1111 and the date 07/29"),
    ("6 of 28", "card good till 6 of 28"),
    ("BRI004", "BRI004 Brindle Joinery 30d"),
    ("20-71-64 / 30289378", "Brindle Joinery 20-71-64 / 30289378"),
    ("5 3 1 / 0 6 9 / 3 8 2", "it says 5 3 1 / 0 6 9 / 3 8 2"),
    ("cus_Qz81Lm4407Tx", "closed cus_Qz81Lm4407Tx today"),
    ("eight one five", "the back says eight one five"),
    ("twenty second nov 2001", "that would be twenty second nov 2001"),
    ("Nov 4", "her birthday is Nov 4"),
    ("6619", "row,last4,born\n1,6619,1971-02-02,D"),
    ("1971-02-02", "row,last4,born\n1,6619,1971-02-02,D"),
])
def test_strict_mode_hides_short_and_spoken_values(value, text):
    assert value not in visible(text, PatternResolver(strict=True))


def test_a_vault_is_strict_unless_told_otherwise():
    assert "X4412907" not in visible("X4412907 as discussed")


@pytest.mark.parametrize("text", [
    "Rent went up in May and she asked why",
    "One of them may be wrong, so check both",
])
def test_strict_mode_leaves_ordinary_words(text):
    assert visible(text, PatternResolver(strict=True)) == text


def test_strict_mode_keeps_prices_and_small_numbers():
    text = "12 items at $1,250.00 each, 15% off, room 210, since 2019"
    assert visible(text, PatternResolver(strict=True)) == text


@pytest.mark.parametrize("name, kind", [
    ("ssn", "SSN"), ("SocialSecurityNumber", "SSN"), ("dateOfBirth", "DOB"), ("DOB", "DOB"),
    ("card_number", "CARD"), ("cardCvv", "CARDINFO"), ("passportNo", "GOVID"),
    ("driver's license", "GOVID"), ("iban", "IBAN"), ("SWIFT code", "BIC"),
    ("routing_number", "ROUTING"), ("Account Number", "ACCOUNT"), ("BANKN", "ACCOUNT"),
    ("customerName", "PERSON"), ("Customer ID", "CUSTOMERID"), ("KUNNR", "CUSTOMERID"),
    ("vendor_name", "ORG"), ("NAME1", "ORG"), ("LIFNR", "VENDORID"), ("vendorTaxId", "TAXID"),
    ("docket_number", "CASE"), ("settlementAmount", "AMOUNT"), ("plaintiff", "PERSON"), ("contact", "PERSON"),
    ("quantity", None), ("status", None), ("has_passport", None), ("order_date", None),
    ("description", None), ("country", None), ("product_name", None), ("token_count", None),
])
def test_field_names(name, kind):
    path = f"$[*].{name}"
    assert FieldNameResolver().classify_fields([path]).get(path) == kind


def test_a_field_is_read_together_with_its_parent():
    paths = ["$.customer.name", "$.vendor.name", "$.product.name", "/order/passport/number"]
    assert FieldNameResolver().classify_fields(paths) == {
        "$.customer.name": "PERSON", "$.vendor.name": "ORG", "/order/passport/number": "GOVID"}


def test_csv_hides_whole_columns():
    table = (
        "customer_name;SSN;LIFNR;amount;note\n"
        "Lee;219-09-9999;V1;10;Lee paid\n"
        "\"Vance; Ada\";n/a;V2;20;card 4111 1111 1111 1111\n"
    )
    clean = visible(table, method="tokenize_csv")
    for value in ("219-09-9999", "V1", "V2", "Vance", "4111"):
        assert value not in clean
    rows = list(csv.reader(io.StringIO(clean), delimiter=";"))
    assert rows[0] == ["customer_name", "SSN", "LIFNR", "amount", "note"]
    assert [r[3] for r in rows[1:]] == ["10", "20"]


def test_customer_and_vendor_lists_hide_names_anywhere():
    lists = KnownValuesResolver({"ORG": ["Halden Marine"], "PERSON": ["Ada Vance"]})
    clean = visible("told halden marine that ADA VANCE called", PatternResolver(), lists)
    assert "halden" not in clean and "VANCE" not in clean


def test_hiding_twice_changes_nothing_more():
    vault = TokenVault()
    t = SemanticTokenizer(vault)
    record = {"customer_name": "Ada Vance", "ssn": "219-09-9999", "note": "SSN 219-09-9999"}
    once = t.tokenize(record)
    assert t.tokenize(once) == once
    mixed = t.tokenize({"customer_name": f"Dr. {once['customer_name']} Jr."})
    assert vault.value_of(mixed["customer_name"]) == "Dr. Ada Vance Jr."


@pytest.mark.parametrize("text, hidden", [
    ("odalys says the router drops", "odalys"),
    ("call QUINT-FERREIRA or Odalys", "Odalys"),
    ("Grant will call", "Grant"),
    ("O'Brien-Grant, Odalys", "Odalys"),
])
def test_one_name_from_the_customer_list_is_enough(text, hidden):
    lists = KnownValuesResolver({"PERSON": ["Odalys Ferreira-Quint", "Grant O'Brien"]})
    assert hidden not in visible(text, lists)


def test_everyday_words_are_not_taken_for_names():
    lists = KnownValuesResolver({"PERSON": ["Grant Long", "May Price"], "ORG": ["Will Co"]})
    text = "we may grant a long extension if the price is right"
    assert visible(text, lists) == text


def test_a_large_customer_list_is_fast():
    names = [f"Aa{i:x}q Zz{i:x}k" for i in range(100_000)]
    lists = KnownValuesResolver({"PERSON": names})
    text = "Order 1 for " + " and ".join(names[::5000]) + " shipped. " * 2000
    started = time.perf_counter()
    clean = visible(text, lists)
    assert time.perf_counter() - started < 2
    assert "Zz" not in clean
