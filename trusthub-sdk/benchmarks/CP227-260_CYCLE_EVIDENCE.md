# CP227–CP260 cycle evidence — 15 December 2026

This is a fork-only research checkpoint, not a release, upstream submission, independent qualification or claim of a prize. The upstream source inspected is `71f765ceba545b00b87144781ff46b342a8d1c32`. No set E access or new external opportunity research in this cycle.

## Decisions and evidence

| CP | State | Evidence / decision |
|---|---|---|
| 227 | completed | [Exact boundary diagnostic](https://github.com/SamDevlab/Trust-Hub/actions/runs/49658416131): 836 document evaluations, three recovered complete values, zero lost covered nonspace characters or additional false positives in the evaluated corpora. |
| 228–229 | completed | [Portuguese contact and amount rules](https://github.com/SamDevlab/Trust-Hub/actions/runs/49661314796): 13/13 probes; compact 60/60 full; GLiNER 57/60 full. |
| 230–232 | completed | [Generated invariants](https://github.com/SamDevlab/Trust-Hub/actions/runs/49664039423): 5,000 generated cases and five additional scenarios per OS, identical outcomes. |
| 233 | completed with limitations | [Portuguese consolidated rules](https://github.com/SamDevlab/Trust-Hub/actions/runs/49667204430): both models 60/60 complete on reused data; GLiNER 88 vs compact 2,998 ordinary characters. Not independent validation. |
| 234–236 | completed, alternatives rejected | [Segmentation](https://github.com/SamDevlab/Trust-Hub/actions/runs/49667848986): no useful joint coverage/preservation gain. |
| 237–240 | completed, GLiNER selected for continued lab work | [Combination policies](https://github.com/SamDevlab/Trust-Hub/actions/runs/49668138260): union adds coverage and ordinary text; bounded alternatives fail to justify cost. |
| 241–242 | completed | [Control attribution](https://github.com/SamDevlab/Trust-Hub/actions/runs/49668478929): missing raw spans for 15 address and seven amount characters; strict 24/26 full. |
| 243–247 | completed with limitations | [Contextual recovery](https://github.com/SamDevlab/Trust-Hub/actions/runs/49668923015): conservative recovery yields 26/26 on reused controls and 31/31 on 24 new author-created controls; local-ordinary filter loses 10 previously protected characters on D, reject for promotion. |
| 248 | completed with limitations | [Isolated patch](https://github.com/SamDevlab/Trust-Hub/actions/runs/49669105730): baseline 4 failing/3 passing targeted tests; patch 7/7 on Linux and Windows. Linux 1,625 pass/2 skip/1 xfail. Windows 1,624 pass/2 fail/1 skip/1 xfail. |
| 249 | completed | [Paired Windows attribution](https://github.com/SamDevlab/Trust-Hub/actions/runs/49672096141): both ledger and guard failures reproduced twice with upstream and twice with patch. [Frozen candidate](https://github.com/SamDevlab/Trust-Hub/actions/runs/49672222870): 10 hash-verified shards, 40 documents. |
| 250 | decision HOLD | No qualifying submission for #10. Candidate 175/175 official, 171/175 full, 95 extra values, 733 ordinary chars; archived Qwen 165/175,164/175,60,886. Minimum official retention 100%, full 99.415%. Extra-value gate fails. No tuning on reference. |
| 251 | audit completed | PR #34 exact head 2691ab2508cb015b884a0632911c8163fb09ee32: 10/10 contract tests per OS; original cross-platform quality limitation remains. |
| 252 | audit completed with human review pending | PR #35 exact head 23bc888bf20e76c2cb76f9212df437b5408c25c6: 20 docs, 60 unique unambiguous nonoverlapping annotations, four controls. Preserve draft. |
| 253 | audit completed | PR #37 exact head 7df6ad4ad19157ae53db2dedb5267fcaa5b6f5a0: 10/10 tests per OS; additional seeds 211–213 (36 synthetic agents) reproduce zero of 18 cases detected, zero of 18 controls alerted by shipped detector. Novelty baseline detects 18/18 and alerts 6/18 controls, 14.6093 false alerts/agent-week. No production inference. |
| 254 | completed | PR #38 exact head 6b35af2e7e30ed401aa51017353dd670de6bc10f: scoped lint passed, 1,618 passed/2 skipped/1 xfailed, pip check clean. [Matrix](https://github.com/SamDevlab/Trust-Hub/actions/runs/49672314956). |
| 255 | scoped audit completed | No known vulnerabilities reported by pip-audit in Linux SDK environment; pip check clean in tested environments. Not comprehensive security assurance. |
| 256 | completed with limitations | Targeted cross-platform parity for structural patch, compact contract, behavioral harness and cost benchmark; Windows general-suite failures reproduced upstream. |
| 257 | completed with limitations | [Cost evidence](https://github.com/SamDevlab/Trust-Hub/actions/runs/49672433698): 100k chars/1k exact-mixed findings median original/fixed Linux 1.631/1.759 ms, Windows 1.460/1.560 ms. Eager mask adds memory even without exact findings; [lazy allocation](https://github.com/SamDevlab/Trust-Hub/actions/runs/49672640511) passed on both platforms: 7/7 targeted regressions per OS, exact output parity across eight cost scenarios per OS. No-exact, 100k-character/no-finding peak traced memory 201,074 → 101,017 bytes (49.8% reduction). No new full suite was run on the optimized variant. |
| 258 | completed with limitations | [Contribution matrix](https://github.com/SamDevlab/Trust-Hub/actions/runs/49672314956) 6/6 jobs successful; full original patch qualification CP248 completed on both platforms. [Repeat patch matrix](https://github.com/SamDevlab/Trust-Hub/actions/runs/49672096018) Linux 1,625 pass/2 skip/1 xfail, Windows repeat still running at closure. The repeat is redundant for this research-cycle decision, not a passed gate. |
| 259 | completed | This evidence document, amended with final qualification outcomes. |
| 260 | closed with limitations | All 34 planned checkpoints have an evidence-backed outcome, including negative and HOLD decisions. No claim of prize qualification, merge or release. External review and redundant Windows rerun remain outstanding. |

## Contribution and payment status

PRs #34, #35, #37 and #38 are open and mergeable; no recorded formal reviews, no changes to their branches in this cycle. The private maintainer evaluation, human linguistic review, and clarification of the extra-value criterion remain external dependencies.

Potential: two USD 750 prizes, plus an unaccepted USD 150 Runbox proposal. Received: USD 0 confirmed. No cash or revenue share is claimed. No new upstream PR, merge, deployment, release or external research was performed in this cycle. The independent structural patch remains in fork-only qualification.

AI-assisted development and review. The new controls are author-created and cannot substitute for the maintainer's independent documents. The comparative latency measurements are isolated CI diagnostics, not hardware-independent performance guarantees.

## Final decision — CP260

CYCLE CLOSED / PASS_WITH_LIMITATIONS. All 34 planned activities have been dispositioned. The #10 candidate is HOLD (95 vs 60 extra values); no qualifying PR submitted. The optimized overlap patch is suitable for further independent review, not declared release-ready. The project's CONTRIBUTING.md requests issue confirmation before starting; no unsolicited upstream issue or PR was opened. All four existing PR heads were rechecked unchanged, open and mergeable. PR #35 remains draft. No maintainer reply to the #10 clarification or Runbox proposal was observed. The two Windows failures were reproduced with and without the original overlap patch; no thresholds or ACLs were changed. The redundant Windows full-suite rerun is still running and the optimized variant has targeted rather than full-suite validation. Potential rewards are not earnings; confirmed cash received is USD 0.
