# FI-JEPA paper

This manuscript reports the closed, negative/boundary result from protocol
`FIJEPA_MACRODATA_PAPER_V1_20260909`. Its numerical table comes from the retained
`experiments/paper_results.json`. The operator-split row remains a non-identifying
control; three-seed uncertainty is descriptive.

## Verify and regenerate the canonical saved-evidence table

Run these commands from the repository root with Python and NumPy installed:

```bash
python scripts/check_paper_evidence_gate.py
python -m unittest discover -s tests -p test_paper_evidence_gate.py -v
python scripts/make_canonical_paper_assets.py
```

The generator validates the retained rows and paired summaries before writing
`paper/generated/canonical_results_table.tex` and
`paper/generated/canonical_results_summary.md`. These reporting commands require
no model training, checkpoint inference, or new outcome access. The historical
`scripts/make_paper_assets.py` reads older result families and loads model
checkpoints; its figures are not inputs to the current manuscript.

## Compile the manuscript

With a complete LaTeX installation, run from the repository root:

```bash
cd paper
pdflatex -no-shell-escape -interaction=nonstopmode -halt-on-error -file-line-error main.tex
pdflatex -no-shell-escape -interaction=nonstopmode -halt-on-error -file-line-error main.tex
```

The local style file `arxivrefined.sty` is included. Inspect the resulting log for
overfull boxes and unresolved references, and visually review the PDF before
sharing it. A successful build verifies reporting, not scientific reproduction
or conference readiness.

## Provenance

The current result artifact matches `experiments/PAPER_RUN_RECEIPT.txt`.
`paper/PREPRINT_RECEIPT.txt` records a different historical result hash; that
discrepancy is preserved in
[`audit/FIJEPA_V1_READER_CLOSEOUT.md`](../audit/FIJEPA_V1_READER_CLOSEOUT.md).
New reporting receipts bind the exact current source and saved artifact without
rewriting the original receipts. See the
[2026-11-19 saved-evidence review](../research/SAVED_EVIDENCE_REVIEW_20261119.md)
for the latest bounded verification.
