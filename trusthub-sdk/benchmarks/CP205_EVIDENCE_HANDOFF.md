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

### Matched normal-case comparison: partial

CP197: https://github.com/SamDevlab/Trust-Hub/actions/runs/49515079245
CP200: https://github.com/SamDevlab/Trust-Hub/actions/runs/49518053519

Eight completed Qwen shards (3,13,23,33,43,53,63,73). The corresponding
CP200 records were joined by shard ID and exact canonical input SHA-256.
32 documents, 138 labels, 1,907 annotated nonspace characters.
Two reference shards (83,93) still in progress at the time of extraction.

| Candidate / policy | Official hidden | Fully hidden | Extra values | Extra nonspace characters |
|---|---:|---:|---:|---:|
| Qwen2.5:7b / default | 128/138 | 127 | 46 | 654 |
| Compact / default | 116/138 | 111 | 21 | 533 |
| Compact / strict | 137/138 | 133 | 71 | 877 |
| Compact / strict-amount | 137/138 | 133 | 88 | 980 |
| GLiNER / default | 110/138 | 108 | 19 | 164 |
| GLiNER / strict | 138/138 | 134 | 69 | 508 |
| GLiNER / strict-amount | 138/138 | 134 | 86 | 611 |

No frozen candidate in this partial comparison meets both normal coverage
and extra-value constraints. Do not use the reference sample to tune
thresholds or select individual examples. The character metric is
supplementary, and policy differences are explicitly disclosed.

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
