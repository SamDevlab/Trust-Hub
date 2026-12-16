# CP350 — frozen defense closeout and decision record

Status: diagnostic work complete; HOLD for issue #10 submission. No new candidate promoted.

## Verified evidence

- [CP345](https://github.com/SamDevlab/Trust-Hub/actions/runs/49854439374): 4320 development evaluations; identical measured metrics, no paired losses, no improvement. Candidate rejected.
- [CP346](https://github.com/SamDevlab/Trust-Hub/actions/runs/49854593277): 1919 ordinary characters hidden as ORG, 1811 covered initially only by the model; source overlap is not counterfactual causality.
- [CP347](https://github.com/SamDevlab/Trust-Hub/actions/runs/49855891247): 72 fictional texts, 120 correlated annotation views. All annotated confidential organizations hidden, zero public organizations completely preserved. Does not establish population performance.
- [CP348](https://github.com/SamDevlab/Trust-Hub/actions/runs/49870398615): initial rule overlap, any-code 3714 ordinary / 1313 sensitive characters, including 1638 / 858 exclusively covered. Not grounds to delete a rule.
- [CP349](https://github.com/SamDevlab/Trust-Hub/actions/runs/49871448273): job 153682445041 SUCCESS, workflow head 759ba9baf17b528d8b4d5e4a11945681853a5e8e. 360 reused A–D development documents, SHA256 08d86549eff6c7a656766188b26f4d62eb560cb1ec08554c6a8c8e92bc0ae0e2; the frozen 40 and set E were excluded.

## Normalized utility (normal condition, non-whitespace source characters outside annotated values)

| Group | Documents | Ordinary characters | Hidden | Preserved |
|---|---:|---:|---:|---:|
| all | 360 | 60740 | 7461 | 53279 (87.7165%) |
| clean | 50 | 9379 | 2102 | 7277 (77.5882%) |
| labelled | 310 | 51361 | 5359 | 46002 (89.5660%) |

316/360 documents lost at least one ordinary character; 49/360 lost more than 25%. Clean controls: 49/50 affected, 22/50 lost more than 25%. These are corpus-conditional annotation-based measurements, not general privacy guarantees.

| Annotation kind | Official substring hidden | Fully hidden | Characters hidden within kind |
|---|---:|---:|---:|
| ORG | 111/116 | 106/116 | 2092/2220 |
| PERSON | 474/478 | 465/478 | 6162/6254 |
 
All labels: 1462/1502 official, 1390/1502 full, 20390/21417 sensitive characters. The official substring metric is weaker than full coverage. Kind-specific character denominators need not be disjoint.

## Promotion gate (proposed internal protocol, not maintainer-approved)

1. A new justified candidate must be version-pinned before evaluation. Keep default SDK behavior and production unchanged.
2. Use independently prepared, consented or fictional annotated documents, separate from development and frozen comparison. Record annotation policy, corpus digest, disjointness check, model and SDK hashes and matching conditions before scoring.
3. Compare on exactly the same inputs: frozen baseline, candidate, and original comparator if available. Report per-condition and per-kind protection, paired losses and ordinary-text denominators; keep failures visible. Require zero observed paired protection losses, no lower retention, no higher ordinary-loss counts, and a strict ordinary-text utility gain on the normal condition; require no regressions on clean controls. Finite samples cannot certify universal protection.
4. Do not promote on the basis of the reused development corpus, aggregate cancellation, or CI success alone. No Qwen superiority claim from CP349: matching utility denominators are unavailable. Confirm the maintainer's acceptance metric, obtain independent evaluation and human review.
5. If no new defensible candidate or independent corpus is available, stop iterative tuning and preserve the current evidence. The issue remains open; no winner or approval is inferred.

No change to detector, production, existing PRs, frozen 40 or E. PR #34 remains open. This closeout is documentation, not a new qualification.
