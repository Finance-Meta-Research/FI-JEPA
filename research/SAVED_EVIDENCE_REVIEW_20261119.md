# Saved-evidence reporting review — 19 November 2026

Reviewed source: `18fec4000e84b28454d6d4435d03d514db8e3efe` from
`Finance-Meta-Research/FI-JEPA`. Work is isolated on
`research/20261119-saved-evidence-review`. The scientific disposition remains
**NEGATIVE / BOUNDARY; v1 CLOSED**.

## Scope and documentation correction

The current manuscript reads only the canonical generated table and makes no
use of the historical figures. However, `paper/README.md` still directed a
reader to `scripts/make_paper_assets.py`. That older helper reads historical
result families, imports Torch, and loads model checkpoints. The paper README
now gives the actual saved-evidence validator, its integrity tests, the canonical
table generator, and the manuscript build commands. No implementation,
manuscript claim, frozen protocol, saved scientific artifact, or prior receipt
was changed.

This review read `AGENTS.md`, `RESEARCH_STATE.json` and all required session
documents before executing the reporting checks. The saved reader, generator,
eleven tests, manuscript, receipts, and all eight workflow definitions were
inspected. GitHub main remained the reviewed commit, no open pull request
duplicated this work, and the proposed branch name was unused at the pre-write
observation.

## Actual verification

The following commands ran locally against the reviewed source with Python
3.12.14 and one-thread numerical-library settings:

1. `python -B scripts/check_paper_evidence_gate.py --artifact experiments/paper_results.json` — **PASS**.
2. `python -B -m unittest discover -s tests -p test_paper_evidence_gate.py -v` — **11 tests passed**.
3. `python -B scripts/make_canonical_paper_assets.py --artifact experiments/paper_results.json --tex <separate-output>/canonical_results_table.tex --md <separate-output>/canonical_results_summary.md` — **PASS**, both outputs byte-identical to tracked generated assets.

The receipt retains the exact interpreter, complete output paths, NumPy version,
commands, durations, exit codes, 60-second command timeouts, and before/after
source hashes. All inspected tracked inputs were unchanged and the working tree
was clean immediately after these checks. The retained command logs are under
[`verification/saved_evidence_20261119/`](verification/saved_evidence_20261119/).

The reader checks all 21 saved report rows against 18 model raw rows and their
raw-context controls, as well as the exact seed/condition matrix and all six
paired summaries. Its corruption tests exercise finite typed metrics,
configuration/signature and protocol drift, paired arithmetic, duplicate JSON,
and safe generator outputs. These checks establish saved-file consistency, not
independent training reproduction or dataset provenance.

## Manuscript consistency and preserved outcome

Independent arithmetic from the saved rows gives full-model mean MSE
`0.920145054658254` and raw-context Ridge mean MSE `0.44192370772361755`. The
full-minus-control paired mean is `+0.4782213469346364`, with retained descriptive
bootstrap interval `[0.4199346601963043, 0.5621477663516998]`. All four metric
directions agree with the manuscript's adverse full-versus-raw comparison.

The full and `no_operator_split` rows have identical saved metrics at each of
the three seeds. Their comparison remains **non-identifying** because the
frozen arms execute the same single predictor stage. Lower mean MSE after the
EMA, finance-regularizer, and memory removals, and mixed per-seed uncertainty
removal differences, also agree with the manuscript. Three-seed intervals remain
descriptive. The raw-context Ridge is a matched downstream control, not a
parameter-matched architecture baseline.

## Source identity and retained discrepancy

The current result artifact SHA-256 is
`525fe5f141bba765b3346c1aca3b327303703e5f98142b0f25d664211e10f7c8`.
It matches `experiments/PAPER_RUN_RECEIPT.txt`; the embedded experiment source
also matches its `0057f325aec0e657bd30b89beb153a9c4c748903` record. The retained
configuration hash matches the artifact's declared configuration hash.

The current table SHA-256 is
`465d6722d137ea06f37b3e82ff0abdb0bd95047334cd66f83c5eb0d54c0a4edf`.
This is the already-retained 8 November layout revision. The summary SHA-256
remains `6d4d3dc41af182b747d59458e8a47f83b90dd6e3573a01483f1ffc70938e5d8b`.

The older `paper/PREPRINT_RECEIPT.txt` instead names result artifact hash
`fa42b42d1ba593dc9bcbb2fa4e3d98fc28715ea210760a0f800ebccd6a7aa493`.
That discrepancy remains unchanged, as already documented in the reader
closeout. This review does not establish the missing historical provenance
chain. A new build can bind today's exact saved bytes to a new PDF; it cannot
retroactively authenticate the older receipt or create a new scientific result.

## Reporting-only PDF and publication boundary

The separate reporting-only PDF build completed from the unchanged manuscript,
style, and generated table. The root coordinator visually inspected all **five
pages** and observed no clipping, broken references, or equation-rendering
defects. All eleven fonts are embedded. The retained log has three underfull
horizontal-box warnings and no overfull boxes or unresolved references.

The newly retained
[PDF](verification/saved_evidence_20261119/FI_JEPA_Negative_Result_2026-11-19.pdf)
has SHA-256
`7ca3f91d2ea5e89e5ff85e20076d83619353814e5493ea304326407255412905`.
Its [build receipt](verification/saved_evidence_20261119/build_receipt.json),
both build-pass logs, final LaTeX log, and embedded-font listing are retained
alongside it. This is an additive reporting artifact; the historical
`paper/main.pdf` and `paper/PREPRINT_RECEIPT.txt` remain unchanged. The source
identity check was independently repeated; the visual inspection is attributed
to the root coordinator, not claimed as an additional independent visual review.

All eight source workflow triggers were reviewed. An ordinary push to
`research/20261119-saved-evidence-review` matches none of them. The canonical
outcome-generating suite and its reporting writer are limited to the older
`research/fijepa-paper-evidence-20260909` branch. This change creates no pull
request, tag, workflow dispatch, main merge, release, or deployment.

No training, model inference, protected-data evaluation, paid compute, new
scientific outcome, or successor experiment was run. The full model correctness
suite was not rerun because this change alters only reporting documentation and
additive receipts. Conference readiness is not established. Any successor
remains a separately authorized, prospective frozen study.
