# CP341 — frozen defensive evaluation handoff

Status: PASS_WITH_LIMITATIONS for the handoff; HOLD for upstream submission or prize qualification.

The new PR #40 for issue #10 prompted a narrow reassessment on 2026-12-16. No changes to PR #34, #35, #37, #38, model thresholds, or production defaults. No access to set E or private evaluation data. The local GLiNER strict candidate is not a new model.

## Verified execution

[Run 49787884625](https://github.com/SamDevlab/Trust-Hub/actions/runs/49787884625) SUCCESS, job 153387591678, head a4d7ff542cbc6d6b88b735053f323bab445ca1f0. Actual upstream SDK base 71f765ceba545b00b87144781ff46b342a8d1c32; frozen resolver and metrics reference 84335c83b4b437ca3afbf83e73929860d34f6a5d; verified GLiNER artifact from run 49527726052. Forty reused synthetic development documents selected from A–D, input SHA-256 4f27e6bc03454cca5263f40ca3a669777792ce54630fd711df9f175dfe0ddb4e. Normal and five existing published defensive cases, 240 document evaluations. No newly designed attacks.

Normal case: 175/175 official hidden; 171/175 fully hidden; 2423/2455 sensitive nonspace characters hidden; 95 extra values, 733 extra ordinary nonspace characters. All six clean source documents changed. Mean 75.76 ms; median 72.79 ms on this runner, not a hardware-independent guarantee. Minimum retention: 175/175 official (100%), 170/171 full (99.4152%) over the five published cases. The minimum in this fixed subset is not the previous full A–D minimum.

Prior matched normal-case Qwen reference: 165/175 official, 164 full, 60 extra values, 886 extra characters. The frozen candidate reproduces its previous normal-case aggregate, but remains 35 extra values above Qwen and 153 extra characters below. Both metrics remain material; the maintainer's interpretation is pending. No claim of private qualification.

## Reproduction and scope

Use the exact workflow above in a disposable environment and retain the four expected artifact hashes. The handoff script accepts an explicitly supplied local labelled synthetic corpus instead of the public development switch, and optionally a local file of the evaluator's existing wrappers. The evaluator retains control of all inputs. The report records hashes, timing, aggregate counts, clean-control changes and retention; it does not emit document contents, vault contents or example misses. Python socket restrictions and offline environment variables are precautions, not a verified OS-level network sandbox. Run offline in an evaluator-controlled environment for stronger assurance. Only the public-development CLI path has been executed; operator-supplied corpus/wrapper CLI path still needs qualification before describing it as independently validated. Private inputs and artifacts must never be sent to the author or committed to a public repo.

This is an evaluation handoff, not a PR or an alternative winner claim. No changes to upstream or existing submitted PRs. Do not select thresholds or tune on the matched sample. The existing closeout remains in force outside this bounded reassessment.
