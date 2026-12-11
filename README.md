# FI-JEPA

A joint-embedding predictive model for macroeconomic time series. The main experiment compared learned representations with a straightforward raw-context Ridge baseline; the baseline performed better.

## Check the results

With NumPy installed:

```bash
python scripts/check_paper_evidence_gate.py
python -m unittest discover -s tests -p 'test_paper_evidence_gate.py' -v
```

For development, use `python -m pip install -e '.[dev]'`.

[Model](src/fijepa/model.py) · [Data](src/fijepa/data.py) · [Training](src/fijepa/trainer.py) · [Evaluation](src/fijepa/evaluation.py)

[Results](FINAL_STATUS_2026-09-30.md) · [Development history](COMPUTATIONAL_GUIDE.md) · [Detailed documentation](PROJECT_REFERENCE.md)
