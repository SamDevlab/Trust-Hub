"""CP230-232: deterministic property checks for experimental exact boundaries.

No model, network, corpus, or production changes. This is not a proof for
arbitrary resolver inputs. All generated findings have valid bounds.
"""
import json
import random
from collections import Counter

from exact_identifier_boundaries import EXACT, exact_edges
from overlap_email_integrity import BASELINE, evaluate_doc, mask
from trusthub.vault.resolvers import Finding

EXACT_RULES = sorted(EXACT)
OTHER = (("PERSON","synthetic"),("ORG","synthetic"),("NUMBER","any-code"),
         ("DATE","any-date"),("EMAIL","model"),("ADDRESS","synthetic"))
ALPHABET = "aZ0éç漢\u0301.@-+()/:_ \t,;!"


def check(text, findings, taken):
    old = mask(text, BASELINE(text, findings, taken))
    result = exact_edges(text, findings, taken)
    new = mask(text, result)
    assert result == exact_edges(text, findings, taken)
    reserved = {i for a,b in taken for i in range(a,b)}
    all_findings = {i for f in findings for i in range(f.start,f.end)}
    exact = {i for f in findings if (f.kind,f.rule) in EXACT
             for i in range(f.start,f.end)}
    for i in range(len(text)):
        assert not new[i] or (i in all_findings and i not in reserved)
        assert not old[i] or new[i], "Existing mask coverage lost"
        assert i not in exact or i in reserved or new[i], "Exact span coverage lost"
    if not exact:
        assert result == BASELINE(text, findings, taken)
    return sum(bool(b and not a) for a,b in zip(old,new,strict=True))


def randomized():
    rng = random.Random(230232)
    stats = Counter()
    for _ in range(5000):
        text = "".join(rng.choice(ALPHABET) for _ in range(rng.randint(1,90)))
        findings = []
        for _ in range(rng.randint(0,20)):
            a = rng.randrange(len(text))
            b = rng.randint(a+1,len(text))
            kind,rule = rng.choice(EXACT_RULES+list(OTHER))
            findings.append(Finding(a,b,kind,rule))
        # Generate non-overlapping reservations using disjoint sampled boundaries.
        points = sorted(rng.sample(range(len(text)+1),
                                   min(len(text)+1,2*rng.randrange(4))))
        taken = list(zip(points[::2],points[1::2]))
        gained = check(text,findings,taken)
        stats["cases"] += 1
        stats["changed_cases"] += int(gained>0)
        stats["gained_characters"] += gained
    assert stats["changed_cases"] > 0
    return stats


def integrated():
    cases = [
        ("Notice for a.b@example.org.",
         "a.b@example.org","EMAIL","email",1),
        ("Administrative note: (192.0.2.12).",
         "192.0.2.12","IP","ipv4",3),
        ("Long description of record: 123-45-6789.",
         "123-45-6789","SSN","ssn",3),
        ("Long description of contact: +00 0000-0000.",
         "+00 0000-0000","PHONE","phone-international",1),
    ]
    for text,value,kind,rule,cut in cases:
        a=text.index(value)
        findings=[Finding(0,a+cut,"PERSON","synthetic"),
                  Finding(a,a+len(value),kind,rule)]
        check(text,findings,[])
        doc={"text":text,"sensitive":[{"kind":kind,"value":value}]}
        row=evaluate_doc(doc,findings,exact_edges)
        assert row["fully_hidden_values"]==1
    # Overlapping exact values, unicode combining marks, and reserved spans.
    text="é\u0301.a-b"
    findings=[Finding(0,4,"EMAIL","email"),Finding(2,len(text),"IP","ipv6")]
    check(text,findings,[(1,2)])
    return len(cases)+1


if __name__=="__main__":
    stats=randomized()
    print(json.dumps({"cp230_232":True,"randomized":stats,
                      "integration_cases":integrated(),
                      "automatic_promotion":False},sort_keys=True),flush=True)
