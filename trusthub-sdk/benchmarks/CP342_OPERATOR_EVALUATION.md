# CP342 — local evaluator input and confidentiality qualification

On 2026-12-16 the author of upstream PR #40 disclosed that the earlier comparison used a saved Qwen baseline, not a same-commit rerun, and that the strict/context rules account for part of the reported coverage. No winner or new maintainer metric decision was established.

Candidate evaluation code only: no detector weights, thresholds, rules, production defaults or existing upstream PRs changed.

[Run 49800387871](https://github.com/SamDevlab/Trust-Hub/actions/runs/49800387871), job 153430707962, tested head f492c99b910763ac8cb9c921d43079700b170343: SUCCESS. The real upstream SDK and frozen GLiNER artifact were used on invented local inputs. Eighteen operator CLI tests passed; existing vault unit regression 269 passed, one xfailed. Covers malformed corpus and wrapper files, existing output preservation, output/input separation, operator text preservation, aggregate-only report, anonymous case identifiers and POSIX mode 0600. The valid fixture comprises two invented documents with one email label and one clean control, and a simple presentation wrapper; not an independent adversarial qualification.

The operator supplies local synthetic documents and retains the output. Do not upload private evaluation inputs or reports to the fork. Use an evaluator-controlled offline environment; Python socket restrictions do not prove OS-level network isolation. The output includes aggregate metrics and hashes, not raw text. Native libraries, operating-system logs and other processes are outside the tested confidentiality scope. Full SDK suite, Windows ACLs and private unseen data were not qualified in this checkpoint.

Disposition: PASS for the tested local handoff path on Linux; HOLD for submission or qualification of issue #10. No set E access, new attack development, tuning, upstream PR or merge. The frozen CP341 count/character tradeoff remains unresolved.
