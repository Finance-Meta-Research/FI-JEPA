# FI-JEPA · Macroeconomic time series

Does a learned representation improve prediction over a Ridge regression that sees the raw input history?

Across three paired seeds, the raw-history baseline performed better. The learned representation increased mean squared error by **0.4782** on average. Removing the operator split left the error unchanged in all three runs, so that comparison cannot identify the split’s contribution.

[Results table](paper/generated/canonical_results_summary.md) · [Study limitations](FINAL_STATUS_2026-09-30.md) · [Saved results](experiments/paper_results.json)

## Verify the reported numbers

The [checker](scripts/check_paper_evidence_gate.py) uses NumPy to recompute summaries from the saved rows. It runs without training the model. From the repository root, run

```bash
python -m pip install numpy
python scripts/check_paper_evidence_gate.py
python -m unittest discover -s tests -p 'test_paper_evidence_gate.py' -v
```

For development, use `python -m pip install -e '.[dev]'`.

[Model](src/fijepa/model.py) · [Data](src/fijepa/data.py) · [Training](src/fijepa/trainer.py) · [Evaluation](src/fijepa/evaluation.py)

[Development history](COMPUTATIONAL_GUIDE.md) · [Detailed documentation](PROJECT_REFERENCE.md)
