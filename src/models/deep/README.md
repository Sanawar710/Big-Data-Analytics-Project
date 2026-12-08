# Deep-learning baselines (placeholder, not implemented here)

The instructor's list also includes LSTM, CNN, encoder-only, decoder-only and encoder-decoder
transformers. They are **out of scope for the PySpark code base** and are implemented separately.
This package is reserved so they plug into the same data and evaluation:

| Input | Where it comes from | Natural model |
|---|---|---|
| Late-delivery tabular features (time split) | `src/features/late_delivery.py` + `src/common/splits.py` (read the Parquet in `data/processed/order_items`) | encoder-only transformer (FT-Transformer style), MLP / 1-D CNN |
| Weekly demand series per department | `src/features/demand.py` | LSTM, 1-D CNN, encoder-decoder transformer |

Rules for any model added here:
1. Use the same splits (`configs/config.yaml -> splits`) and call `src.common.leakage.assert_no_leakage`.
2. Report the same metrics via `src.evaluation.metrics` (export predictions to a Spark/pandas frame).
3. Write results to `results/deep/` so they sit next to the PySpark baselines in the comparison.
