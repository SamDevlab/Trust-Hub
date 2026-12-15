# CP205 — Issue #10 evidence handoff (2026-12-15)

## Status: HOLD — no prize claim

This report is based on decoded GitHub Actions logs, not the ZIP download
that was denied by Codex Cloud's environment policy. There is no need to
change that policy to obtain the aggregate numbers below. The original
Codex branch and upstream main are unchanged.

### Completed Codex benchmark

Source: https://github.com/SamDevlab/Trust-Hub/actions/runs/49513520591
Job 152434147276; source commit 3f89cf261d8d94a6ad3b95e993cb4d4fb6f32cde.
40 development documents from A–D; 175 sensitive labels; 67 names.

| Candidate | Official hidden | Fully hidden | Extra values | Extra nonspace characters | Minimum official retention |
|---|---:|---:|---:|---:|---:|
| cp174-consolidated-direct-ort | 146/175 | 144 | 26 | 219 | 100% |
| compact-ner-fp32 | 137/175 | 128 | 27 | 237 | 97.0803% |
| compact-ner-int8 | 137/175 | 128 | 18 | 209 | 97.0803% |

All three passed the development retention target; reference_comparison
was null in all three reports. The canceled earlier run is not evidence.

### Matched normal-case comparison: complete

CP197: https://github.com/SamDevlab/Trust-Hub/actions/runs/49515079245
CP200: https://github.com/SamDevlab/Trust-Hub/actions/runs/49518053519

All ten shards completed; 40 documents, 175 labels, 2,455 annotated
nonspace characters. Candidate rows joined by shard ID and exact input
SHA-256. The aggregate reference job succeeded (152464881251).

| Candidate / policy | Official hidden | Fully hidden | Extra values | Extra nonspace characters |
|---|---:|---:|---:|---:|
| Qwen2.5:7b / default | 165/175 | 164 | 60 | 886 |
| Compact / default | 152/175 | 147 | 26 | 622 |
| Compact / strict | 174/175 | 170 | 95 | 1133 |
| Compact / strict-amount | 174/175 | 170 | 114 | 1246 |
| GLiNER / default | 146/175 | 144 | 26 | 219 |
| GLiNER / strict | 175/175 | 171 | 95 | 733 |
| GLiNER / strict-amount | 175/175 | 171 | 114 | 846 |

GLiNER/strict protects more values and hides fewer ordinary nonspace
characters than Qwen, but hides 35 more unnecessary values. None of the
six frozen candidates satisfies both count and character comparisons and
normal coverage. Do not retune on these reference documents.
The exact adjudication metric is for the maintainer to confirm.

### CP204 cross-fitted auxiliary classifier

Source: https://github.com/SamDevlab/Trust-Hub/actions/runs/49521183844
Completed successfully, but no nonbaseline threshold passed every
predeclared research gate. 959 training examples, 231 positive.
At threshold 0.90, incremental character precision was 94.1748% and no
previously hidden gold characters were lost, but clean-document changes
increased from 21 to 23. Baseline retained.

### Coordination

Codex: use the above verified aggregate logs; do not rerun the slow
reference per candidate. Continue the E2E gateway validation with the
documented service setup if available; the isolated hosted test result
does not establish full-suite success. ChatGPT's independent CP202 run
passed 7 metric tests and 1,628 non-E2E tests, with 2 skipped and 1
expected failure. Source: https://github.com/SamDevlab/Trust-Hub/actions/runs/49518865906.

Preserve the PR #34 head, avoid further access to E, and respect pending
maintainer confirmations for point-bearing issues. An issue #10
submission must be distinct from issue #9 and satisfy the one-solution
one-prize rule. Independent maintainer evaluation remains necessary.


### CP206–CP215 follow-up (2026-12-15)

- CP206: rule-family subsets; selected any-code on A–C, failed reused D
  diagnostic (360/385). No promotion. GLiNER verified artifact preserved.
  https://github.com/SamDevlab/Trust-Hub/actions/runs/49527726052
- CP211: 14 semantic corroboration configurations; no eligible candidate.
  https://github.com/SamDevlab/Trust-Hub/actions/runs/49571351880
- CP212: oracle-only diagnostic shows that perfect candidate selection
  could raise official protection from 992/1117 to 1093/1117 without
  increasing extra-value count (225). Never use oracle as inference.
  https://github.com/SamDevlab/Trust-Hub/actions/runs/49581046031
- CP213: 18 cross-corpus contextual ranking configurations; no eligible
  candidate. https://github.com/SamDevlab/Trust-Hub/actions/runs/49596810740
- CP214: 16 contrastive semantic label configurations; no eligible candidate.
  Best official coverage 1011/1117; incremental character precision 71.60%.
  https://github.com/SamDevlab/Trust-Hub/actions/runs/49609241248
- CP215: 16 newly authored synthetic documents, eight clean controls,
  26 labels; freeze three existing policies, compare with local Qwen on
  exact matched inputs. This is author-created diagnostic data, NOT an
  independent maintainer exam. No selection or tuning on these controls.
  https://github.com/SamDevlab/Trust-Hub/tree/lab/cp215-independent-synthetic-controls

Adjudication question on ordinary text metrics remains unanswered:
https://github.com/smaan712gb/Trust-Hub/issues/10#issuecomment-7744642339
No additional prize qualification claim. Preserve PR #34 and exclude E.

### CP215 completed — author-created controls

[All eight comparisons and matched aggregation passed](https://github.com/SamDevlab/Trust-Hub/actions/runs/49612223529). 16 documents, 26 values, eight clean controls; all four input digests matched.

| Detector | Official hidden | Fully hidden | Extras | Extra characters | Clean controls changed |
|---|---:|---:|---:|---:|---:|
| Qwen default | 26/26 | 26 | 5 | 323 | 5/8 |
| GLiNER default | 24/26 | 17 | 6 | 50 | 5/8 |
| GLiNER strict | 25/26 | 24 | 20 | 162 | 8/8 |

Neither local GLiNER policy matches normal-case Qwen coverage on this diagnostic. Do not claim qualification or select thresholds on these controls. No new attack tests were run in CP215. Independent maintainer adjudication remains necessary.

### CP216 completed — Portuguese portability diagnostics

[All four frozen policies completed](https://github.com/SamDevlab/Trust-Hub/actions/runs/49617974170) on the exact PR #35 corpus (20 documents, 60 labels, 984 sensitive nonspace characters; SHA-256 e09073a6ade0428a29e2b9fdc41007768bb6c042aca0f38ea888eaaeac5e6b21).

| Policy | Official hidden | Fully hidden | Extra values | Ordinary characters hidden | Clean controls changed | Mean ms |
|---|---:|---:|---:|---:|---:|---:|
| GLiNER default | 37/60 | 35 | 2 | 45 | 0/4 | 66.92 |
| GLiNER strict | 57/60 | 52 | 8 | 89 | 3/4 | 64.38 |
| Compact default | 56/60 | 53 | 13 | 2998 | 4/4 | 7.86 |
| Compact strict | 60/60 | 55 | 13 | 2998 | 4/4 | 7.83 |

The English-focused compact candidate is NOT qualified for pt-BR. Its high substring count hides a serious over-redaction limitation. All four policies use the same input digest; no model selection or tuning was performed. These are synthetic author-created diagnostics, not an independent prize evaluation. No source or submitted PR changed. Preserve PR #34 and continue excluding set E.

### CP217 completed — compact long-span diagnostic

[Successful aggregate diagnostic](https://github.com/SamDevlab/Trust-Hub/actions/runs/49623450568). Frozen compact model, strict rules; fixed reference excluded from A-C and D. The already-inspected pt-BR corpus remains a reused diagnostic.

| Scope | Policy | Official hidden | Fully hidden | Extra values | Ordinary chars | Lost name chars vs submitted |
|---|---|---:|---:|---:|---:|---:|
| A-C | submitted | 1082/1117 | 1041 | 615 | 6346 | 0 |
| A-C | long-span raw fallback | 1078/1117 | 1035 | 618 | 5978 | 25 |
| D | submitted | 368/385 | 355 | 172 | 2332 | 0 |
| D | long-span raw fallback | 362/385 | 343 | 179 | 2236 | 97 |
| pt-BR | submitted | 60/60 | 55 | 13 | 2998 | 0 |
| pt-BR | raw word | 59/60 | 48 | 100 | 2454 | 0 |
| pt-BR | long-span guard | 55/60 | 50 | 14 | 2279 | 69 |
| pt-BR | long-span raw fallback | 58/60 | 51 | 34 | 2680 | 31 |

The fallback removes all ten over-eight-word name spans in A-C but sacrifices protected name characters. The Portuguese result shows that long-span bias is not the sole cause of over-redaction; raw decoding still hides excessive ordinary text. No tested alternative qualifies. Keep submitted #34 unchanged, no tuning on reference or E.
