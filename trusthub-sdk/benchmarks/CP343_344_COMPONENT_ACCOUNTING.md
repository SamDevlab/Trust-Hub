# CP343–344 — frozen component and paired accounting

## CP343: component audit

[Run 49803480928](https://github.com/SamDevlab/Trust-Hub/actions/runs/49803480928), job 153441372850, SUCCESS; source head 0b6aab1987c5e11457569f1188fee582ba154891. 360 reused A–D development documents excluding the fixed 40-reference subset; SHA-256 08d86549eff6c7a656766188b26f4d62eb560cb1ec08554c6a8c8e92bc0ae0e2. Five frozen configurations, 1,800 normal-case evaluations, original SDK, no tuning, new attacks or set E.

| Configuration | Official hidden / 1502 | Full | Extra values | Extra nonspace chars | Clean changed / 50 |
|---|---:|---:|---:|---:|---:|
| Default | 799 | 709 | 26 | 378 | 7 |
| Strict | 984 | 918 | 634 | 5190 | 46 |
| Model alone | 674 | 621 | 244 | 2352 | 23 |
| Default + model | 1292 | 1197 | 267 | 2688 | 26 |
| Strict + model | 1462 | 1390 | 870 | 7461 | 49 |

Strict+model extras: NUMBER 494, ORG 219, DATE 82, CARDINFO 29, PERSON 26, other 20. NUMBER+ORG account for 713/870 = 81.95%. These are final token kinds, not causal attribution to individual rules. No configuration was selected or promoted. Removing broad categories can sacrifice sensitive coverage, as CP279 previously established.

## CP344: retrospective paired evidence

Re-read ten CP197 Qwen job logs and CP200 GLiNER strict job 152449854100. Verified shard IDs, exact SHA-256, four documents per pair, label counts and sensitive-character denominators. Aggregate-only records and computed summaries are in cp344_paired_aggregate.json (commit 70880d06102c4e714733daf8772a4150f1d6433f).

| Metric (GLiNER minus Qwen) | Total delta | Positive / tied / negative groups | Leave-one-group-out range |
|---|---:|---:|---:|
| Official hidden | +10 | 5/5/0 | +5 to +10 |
| Fully hidden | +7 | 4/5/1 | +2 to +8 |
| Sensitive nonspace chars hidden | +70 | 5/3/2 | +34 to +92 |
| Extra values | +35 | 6/2/2 | +24 to +36 |
| Extra ordinary nonspace chars | -153 | 4/0/6 | -190 to -73 |

This sensitivity calculation recomputes sums leaving one existing shard out; it is not a confidence interval, hypothesis test or independent dataset. Lower extras are preferable, higher protected counts preferable. No per-document raw data inspected or new inference run in CP344. The contradiction between extra-value count and extra-character count persists when any single shard is removed.

## Reproduction and decision

Run `python benchmarks/verify_cp344_aggregate.py` from trusthub-sdk or invoke the script by full path; it verifies internal arithmetic and denominators of the archived aggregates, not provenance of GitHub logs. Original runs: https://github.com/SamDevlab/Trust-Hub/actions/runs/49515079245 and https://github.com/SamDevlab/Trust-Hub/actions/runs/49518053519.

PASS_WITH_LIMITATIONS for diagnostic accounting, HOLD for issue #10 submission. No new candidate or claimed win. No new review, merge or metric clarification in latest upstream check. Do not tune on the fixed comparison or inspect E. A genuinely new independently evaluated candidate would be necessary to resolve the tradeoff; no suppression of broad categories based on these diagnostics. Keep #34, #35, #37 and #38 intact.
