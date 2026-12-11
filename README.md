# FI-JEPA

Financial-Informed Joint Embedding Predictive Architecture: a Python/PyTorch implementation for learning latent representations of multivariate macroeconomic time series.

## Quick start

Inspect the retained evidence without training. In a Python environment with NumPy installed:

```bash
python scripts/check_paper_evidence_gate.py
python -m unittest discover -s tests -p 'test_paper_evidence_gate.py' -v
```

For model development, install with `python -m pip install -e '.[dev]'`.

## Explore the code

- [Model and latent representations](src/fijepa/model.py)
- [Data processing](src/fijepa/data.py)
- [Training](src/fijepa/trainer.py)
- [Evaluation](src/fijepa/evaluation.py)
- [Source history and computational guide](COMPUTATIONAL_GUIDE.md)

**Status:** The closed v1 study has a negative/boundary result; it establishes neither trading profitability nor general predictive advantage. [Research status](FINAL_STATUS_2026-09-30.md) · [Full project reference](PROJECT_REFERENCE.md)
