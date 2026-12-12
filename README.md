# FI-JEPA · Macroeconomic time series

Does a learned representation improve prediction over a Ridge regression that sees the raw input history?

Across three paired seeds, the raw-history baseline performed better. The learned representation increased mean squared error by **0.4782** on average. Removing the operator split left the error unchanged in all three runs, so that comparison cannot identify the split’s contribution.

[Results table](paper/generated/canonical_results_summary.md) · [Study limitations](FINAL_STATUS_2026-09-30.md) · [Saved results](experiments/paper_results.json)

## How the model handles multiple horizons

[The target encoder](src/fijepa/model.py#L185-L206) receives a tensor with batch, forecast horizon, time and variable axes. It folds the first two axes into one batch, encodes every future window, then restores the horizon axis. For example, 8 series and 3 horizons make 24 windows. Keeping the horizons separate in the output lets each prediction match its intended future.

For a smaller, independent example of the moving target encoder, try the [synthetic oscillator notebook](https://colab.research.google.com/github/build-the-future-11/Kyrlov-JEPA/blob/8013b62803f77e9afda501bdbb4e7f0a22473c84/labs/01_temporal.ipynb). The macroeconomic results above come from the original study.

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
