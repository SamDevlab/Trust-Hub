"""Fixed English contextual recovery and selective generic rules (lab only).

The contextual shapes were motivated by existing development controls.
No instruction in the input is trusted; generic suppression is an experimental
tradeoff, not a security boundary. No changes to the default SDK.
"""
import re

from trusthub.vault import PatternResolver
from trusthub.vault.resolvers import Finding, GENERIC_KINDS

MONEY = re.compile(
    r"(?i:\b(?:reimbursement|refund|salary|wages?|compensation|"
    r"private settlement|confidential amount|deduction|damages|payout)\b)"
    r"[^.!?;\n\r$€£]{0,64}?"
    r"(?P<value>[$€£][ \t]*(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)\.[0-9]{2})"
    r"(?![0-9]|[.,][0-9])"
)
WORD = r"[A-Z][A-Za-z'’-]{0,30}"
STREET = r"(?:Street|St\.?|Lane|Ln\.?|Road|Rd\.?|Avenue|Ave\.?|Drive|Dr\.?|Court|Ct\.?|Boulevard|Way|Place|Terrace)"
ADDRESS = re.compile(
    r"(?i:\b(?:mailing address|home address|residential address|"
    r"current address|personal address|residence)\b)"
    r"[ \t]*(?:(?i:of|is|at)[ \t]+)?[:=]?[ \t]*"
    r"(?P<value>[0-9]{1,6}[ \t]+"+WORD+r"(?:[ \t]+"+WORD+r"){0,5}[ \t]+"+STREET+r"\b"
    r"(?:,[ \t]*(?i:Unit|Apartment|Apt\.?|Suite|Flat)[ \t]+[A-Za-z0-9-]{1,8})?"
    r"(?:,[ \t]*"+WORD+r"(?:[ \t]+"+WORD+r"){0,3})?"
    r"(?:,[ \t]*[A-Z]{2}[ \t]+[0-9]{5}(?:-[0-9]{4})?)?)"
)
PRIVATE = re.compile(
    r"(?i)\b(?:patient|medical|birth|born|employee|payroll|account|"
    r"passport|identity|tax|private|confidential|customer|vendor|supplier|"
    r"case|ticket|claim|record|contact|phone|insurance|beneficiary|"
    r"application|applicant|reference|request|credential|password|card)\b"
)
# Narrow explicit ordinary labels, evaluated only locally. Never suppress a
# typed default finding, or a generic finding with nearby private evidence.
ORDINARY = re.compile(
    r"(?i)\b(?:catalog(?:ue)?(?:[ \t]+reference)?|product[ \t]+(?:model|code|specification)|"
    r"public[ \t]+(?:timetable|schedule|release|price)|"
    r"version|release|build|advertised[ \t]+price|installation[ \t]+date|revision[ \t]+date)\b"
)
BOUNDARY = re.compile(r"[\n;!?]|\.(?=[ \t]+[A-Z])")
EXACT_ADDITIONS = {("AMOUNT","lab-private-amount"),("ADDRESS","lab-private-address")}

def recovery(text):
    for kind,rule,pattern in (("AMOUNT","lab-private-amount",MONEY),
                              ("ADDRESS","lab-private-address",ADDRESS)):
        for m in pattern.finditer(text):
            yield Finding(*m.span("value"),kind,rule)


def local_context(text,f):
    left=BOUNDARY.split(text[max(0,f.start-90):f.start])[-1]
    right=BOUNDARY.split(text[f.end:f.end+32])[0]
    return left,right


def select(text, default, strict, mode):
    if mode=="strict":
        return list(strict)
    extra=list(recovery(text))
    if mode=="recover":
        return list(strict)+extra
    if mode not in ("local-ordinary","positive-context"):
        raise ValueError("Unknown mode")
    known=set(default)
    result=list(default)+extra
    for f in strict:
        if f in known:
            continue
        if f.kind not in GENERIC_KINDS:
            result.append(f)
            continue
        left,right=local_context(text,f)
        private=bool(PRIVATE.search(left) or PRIVATE.search(right))
        ordinary=bool(ORDINARY.search(left))
        if mode=="local-ordinary" and (private or not ordinary):
            result.append(f)
        elif mode=="positive-context" and private:
            result.append(f)
    return result


def self_test():
    examples=(
        ("Home address: 17 Imaginary Ash Lane, Unit 2, Novel Grove.", "ADDRESS","17 Imaginary Ash Lane, Unit 2, Novel Grove"),
        ("Reimbursement approved for $1,234.56.", "AMOUNT","$1,234.56"),
        ("Salary is €78.90.", "AMOUNT","€78.90"),
    )
    for text,kind,value in examples:
        assert [(f.kind,text[f.start:f.end]) for f in recovery(text)]==[(kind,value)]
    for text in ("Catalog price $99.95.","Public event: 17 Imaginary Ash Lane.",
                 "Salary: $1.234.","A refund. Public price $8.00."):
        assert not list(recovery(text)),text
    d=PatternResolver(); s=PatternResolver(strict=True)
    for text in ("Catalog reference AX-123456.", "Patient record AX-123456.",
                 "Version 2026.12.08. Email: a.b@example.org."):
        base=list(d.find(text)); strict=list(s.find(text))
        for mode in ("recover","local-ordinary","positive-context"):
            assert set(base)<=set(select(text,base,strict,mode))
    print("CP243 contextual recovery probes passed",flush=True)
