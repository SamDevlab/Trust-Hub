# Defensive detector qualification — submission preparation

Status: development evidence only; independent evaluation required.
This branch does not replace the submitted compact name resolver or change
SDK defaults. No claim of prize qualification is made.

## Reproducible results so far

All numbers below refer to synthetic development sets A–D. No new reading
or tuning of set E. Earlier accidental exposure has already been disclosed.

| Policy / detector | Clean hidden | Min retained | Min complete-value retention |
|---|---:|---:|---:|
| Compact / default | 1448/1677 | 98.14% | 97.86% |
| Compact / strict | 1624/1677 | 98.58% | 98.21% |
| GLiNER / strict | 1637/1677 | 99.82% | 99.81% |

Sources:
- https://github.com/SamDevlab/Trust-Hub/actions/runs/49512180666
- https://github.com/SamDevlab/Trust-Hub/actions/runs/49515072247

Strict patterns increase false positives; the default policy may miss
sensitive values. The benchmark compares every normally protected label
with its counterpart under the existing upstream defensive test cases,
rather than counting gains as replacements for losses. Supplementary
character coverage checks reveal partial redactions and ordinary text
included within otherwise legitimate spans.

## Release gate

1. Require complete CP197 Qwen normal-case reference and CP200 candidate
   audit on identical input hashes, all ten shards. Compare the candidate
   with Qwen using the upstream default reference policy. Report the
   actual candidate policy, not a purported identical-policy comparison.
2. Require at least the reference's normal-case protection, no more
   unnecessary values or ordinary nonspace characters, and >=95% retention
   under each published test. Report complete-value retention separately.
3. Verify pinned model artifact and license provenance, optional
   dependencies, CPU-only operation, no network during inference and
   redaction round trips. Reject unsupported artifact schemas.
4. Run SDK non-E2E regressions and model-free metric unit tests.
5. Provide the official evaluator output and ask the maintainer to
   independently assess unseen synthetic documents and new test cases.
   Do not send actual private text to any external service.

The current matched reference is incomplete. On the initial four shards
(16 documents), Qwen protected 42/45 labels, 24 unnecessary values and
374 extra nonspace characters. Compact/default: 41/45, 13, 249.
GLiNER/strict: 45/45, 44, 319. Neither satisfies all comparison gates
on that partial sample. These partial numbers must not be treated as
final results or used to select thresholds on the reference sample.

Reference run: https://github.com/SamDevlab/Trust-Hub/actions/runs/49515079245
Candidate audit: https://github.com/SamDevlab/Trust-Hub/actions/runs/49518053519

Do not open a second prize claim for the same solution while issue #9 is
under consideration. A separate submission should identify its distinct
implementation and ask the maintainer to confirm the one-solution/one-prize
rule if there is overlap. No merge or automatic promotion.
