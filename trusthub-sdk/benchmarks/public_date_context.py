"""Narrow public date context experiment after CP279 attribution.

Only generic day-and-month findings with explicit adjacent public calendar
labels can be dropped. Typed/default findings are never removed. The
conservative private-context veto applies to the whole document, so this
does not claim to classify ambiguous dates or resist arbitrary injection.
"""
import re

from english_contextual_recovery import recovery
from trusthub.vault.resolvers import Finding

PUBLIC_LABEL = re.compile(
    r"(?i)\b(?:public(?:[ \t]+event|[ \t]+schedule|[ \t]+release|[ \t]+timetable)"
    r"|published[ \t]+schedule|release[ \t]+date|catalog(?:ue)?[ \t]+publication[ \t]+date)"
    r"(?:[ \t]+(?:is|on|starts[ \t]+on|scheduled[ \t]+for|will[ \t]+be[ \t]+on))?"
    r"[ \t]*[:=]?[ \t]*\Z"
)
PRIVATE_CONTEXT = re.compile(
    r"(?i)\b(?:birth|born|birthday|dob|card|visa|mastercard|amex|cvv2?|cvc2?|"
    r"expiry|expires?|patient|medical|private|confidential|personal|"
    r"account|passport|identity|payroll|employee|beneficiary|claim|"
    r"case|record|customer|vendor|supplier|insurance|appointment|"
    r"transaction|payment|credential|secret)\b"
)


def select(text, default, strict, mode):
    baseline=list(strict)+list(recovery(text))
    if mode=="strict":
        return baseline
    if mode!="public-date":
        raise ValueError("unknown policy")
    if PRIVATE_CONTEXT.search(text):
        return baseline
    known=set(default)
    result=[]
    for f in baseline:
        if (f.kind,f.rule)==("DATE","day-and-month") and f not in known:
            left=text[max(0,f.start-120):f.start]
            if PUBLIC_LABEL.search(left):
                continue
        result.append(f)
    return result


def probes():
    for text,word,drop in (
        ("Public event: 18 January.","18 January",True),
        ("Release date is 19 February.","19 February",True),
        ("Private record. Public event: 18 January.","18 January",False),
        ("Card expiry: 18 January.","18 January",False),
        ("The meeting is 18 January.","18 January",False),
        ("Public event: \n18 January.","18 January",False),
    ):
        start=text.index(word)
        f=Finding(start,start+len(word),"DATE","day-and-month")
        assert (f not in select(text,[],[f],"public-date"))==drop, (text, drop)
        assert f in select(text,[f],[f],"public-date")
        assert f in select(text,[],[f],"strict")
    print("CP280 public date context probes passed",flush=True)
