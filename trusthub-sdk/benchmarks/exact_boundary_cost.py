"""CP255/257: paired isolated tokenizer overlap cost and defensive properties.

No external inputs or network. Measurements are for the overlap resolver,
not the end-to-end detector. Identical synthetic workloads in both modes.
"""
import json
import random
import statistics
import subprocess
import time
import tracemalloc
from collections import Counter

from trusthub.vault.resolvers import Finding
from trusthub.vault.tokenizer import _without_overlaps

BASE="71f765ceba545b00b87144781ff46b342a8d1c32"


def source_at(commit):
    src=subprocess.check_output(["git","show",commit+":trusthub-sdk/src/trusthub/vault/tokenizer.py"])
    namespace={"__name__":"cp257_original"}
    exec(compile(src,"cp257_original.py","exec"),namespace)
    return namespace["_without_overlaps"]


def workload(n,count,exact):
    rng=random.Random(257000+n+count+int(exact))
    text="".join(rng.choice("abZ9é .@-_+/:") for _ in range(n))
    findings=[]
    for i in range(count):
        a=rng.randrange(n)
        b=min(n,a+rng.randint(1,min(240,n-a)))
        kind,rule=("EMAIL","email") if exact and i%3==0 else ("PERSON","model")
        findings.append(Finding(a,b,kind,rule))
    taken=[(n//2,min(n,n//2+5))]
    return text,findings,taken


def covered(spans):
    out=set()
    for f in spans:
        out.update(range(f.start,f.end))
    return out


def measure(fn,args):
    times=[]
    for _ in range(15):
        t=time.perf_counter_ns()
        fn(*args)
        times.append((time.perf_counter_ns()-t)/1e6)
    tracemalloc.start()
    try:
        fn(*args)
        peak=tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    return {"median_ms":statistics.median(times),"max_ms":max(times),"peak_traced_bytes":peak}


def main():
    old=source_at(BASE)
    prior=source_at("4b73a9edb6a8713634afe0ae8aac47bbfc0fe3ed")
    rows=[]
    for n,count in ((256,4),(4096,60),(100000,1000),(100000,0)):
        for exact in (False,True):
            args=workload(n,count,exact)
            text,findings,taken=args
            a=old(*args); b=_without_overlaps(*args)
            assert covered(a)<=covered(b)
            assert prior(*args)==b, "Optimized patch changed exact boundary behavior"
            if not exact:
                assert a==b
            excluded={i for x,y in taken for i in range(x,y)}
            assert not covered(b)&excluded
            permitted={i for f in findings for i in range(f.start,f.end)}-excluded
            assert covered(b)<=permitted
            promised={i for f in findings if f.rule=="email" for i in range(f.start,f.end)}-excluded
            assert promised<=covered(b)
            # Alternating first-measured implementation reduces order effects.
            pair=(("original",old),("previous_fixed",prior),("optimized",_without_overlaps))
            if exact:
                pair=pair[::-1]
            metrics={name:measure(fn,args) for name,fn in pair}
            rows.append({"characters":n,"findings":count,"exact":exact,
                         "additional_coverage":len(covered(b)-covered(a)),
                         "metrics":metrics})
    print(json.dumps({"cp255_257":True,"scenarios":rows,"diagnostic_only":True,
                      "automatic_promotion":False}),flush=True)


if __name__=="__main__":
    main()
