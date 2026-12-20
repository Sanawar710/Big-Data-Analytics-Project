# Deep-learning baselines

The five deep-learning baselines (LSTM, CNN, encoder-only, decoder-only and encoder-decoder
transformers) are implemented in PyTorch in
[`scripts/final_pipeline.py`](../../../scripts/final_pipeline.py) (functions `torch_models` and
`torch_stage`). They are not in this package because they run on the arrays that the same script's
Spark stage produces, so every model gets the same rows, split and preprocessing.

| Item | Setting |
|---|---|
| Task | Late-delivery risk, binary (same target as the PySpark models) |
| Input | the standardised one-hot feature vector (full, global PCA or block PCA), cut into tokens of 16 values; each token is projected to 64 dimensions and gets a learned position |
| LSTM | 1 layer, 64 hidden units; classify from the last hidden state |
| CNN | two 1-D convolutions (kernel 3, 64 channels) over the tokens, max + mean pooling |
| Encoder-only | BERT-style: `[CLS]` token + 2 bidirectional transformer layers (4 heads) |
| Decoder-only | GPT-style: `[PRED]` token at the end, causal mask, 2 layers |
| Encoder-decoder | `nn.Transformer`, 2 encoder layers, 1 decoder layer with one learned query token |
| Loss / optimiser | `BCEWithLogitsLoss`, AdamW (lr 1e-3, weight decay 1e-4), batch 512, gradient clipping 1.0 |
| Learning-rate schedule | `ReduceLROnPlateau` on validation loss: halve the rate after 2 epochs in a row without a gain of at least 1e-4 (PyTorch `patience=1`: it reduces once the bad-epoch count exceeds 1), floor 1e-5 |
| Early stopping (overfitting) | class `EarlyStopping`: at most 20 epochs; stop after 4 epochs without a validation-loss gain of at least 1e-4 (validation loss rising or flat while training loss falls = overfitting); the best epoch's weights are restored. The rate is halved after the 2nd such epoch, so every network trains at least 2 epochs at the reduced rate before it is stopped |
| Logging | training loss, validation loss and learning rate per epoch (`logs/final_pipeline*.log`) |
| Hardware | CPU, 4 threads, seed 42 |

Results: `results/final/final_results.csv` (family `PyTorch`). See
[`docs/FINAL_UPDATE.md`](../../../docs/FINAL_UPDATE.md).
