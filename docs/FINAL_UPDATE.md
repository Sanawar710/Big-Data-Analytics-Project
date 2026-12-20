# Final update: nine baselines, PCA and its adaptation

Script: [`scripts/final_pipeline.py`](../scripts/final_pipeline.py). Results: `results/final/`.
Slides: built by the same script from the saved results (`--report`).

## 1. Goal and task

Predict, when an order is placed, whether an order item will be delivered late
(`Late_delivery_risk`, 1 = late). Binary classification, positive class = late.
Two questions:

- **Q1** Which of the nine required baselines predicts best, and by how much does it beat the
  shipping-mode rule (predict the training late rate of the order's shipping mode)?
- **Q2** Can PCA, the course's dimensionality-reduction algorithm, shrink the one-hot feature space
  without losing accuracy, and does adapting it to the structure of this data help?

## 2. Dataset

| Item | Value |
|---|---|
| Source | Kaggle `shashwatwork/dataco-smart-supply-chain-for-big-data-analysis` (Constante et al., 2019) |
| File | `data/raw/DataCoSupplyChainDataset.csv`, 91.5 MB, Windows-1252 encoded |
| Size | 180,519 rows (order items) × 53 columns; 65,752 orders; Jan 2015 – Jan 2018 |
| Target | `Late_delivery_risk`; 54.8% late |
| Profile | [DATA_PROFILE.md](DATA_PROFILE.md) (generator artefacts, duplicates, leakage evidence) |

Put the three Kaggle CSVs in `data/raw/` (see the README). The script reads the raw CSV directly;
the Parquet ingestion step is not needed for it.

## 3. Features and leakage

24 order-time input columns (list in `CATEGORICAL` / `NUMERIC` at the top of the script):
9 categorical (shipping mode, payment type, customer segment, market, order region, order country,
customer state, department, category), 9 item and store numbers, 3 basket features computed with a
Spark window over the order, 3 calendar features.

Dropped before any feature is built (`LEAKY_DROPPED`), because they reveal the outcome: real shipping
days, delivery status, shipping date, order status, order profit and profit ratio. In the mid-term
diagnostic a GBT with these columns scored ROC-AUC 1.000 (`results/classification/metrics_all.csv`,
row `gbt_LEAKY_do_not_compare`). `src/common/leakage.assert_no_leakage` refuses to train if any of
them is used.

## 4. Experiment settings

| Setting | Value |
|---|---|
| Split | 80 / 20 train / test; 10% of the training orders held out as validation → 72 / 8 / 20 |
| Split unit | whole orders (no order is split across sets), stratified by label, seeded hash (seed 42), identical on every run (`src/common/splits.random_split_by_group`) |
| Preprocessing | StringIndexer → OneHotEncoder (drop last, unseen → own slot) → VectorAssembler → StandardScaler (mean and std), fitted on training rows only |
| Feature sets | full one-hot vector; global PCA; block PCA (section 6) |
| Validation use | early stopping only (GBT, LightGBM, the five networks); LR and RF never see it |
| Hyper-parameters | fixed before the run (`SPARK_PARAMS`, `TORCH_CFG`); LR / RF / GBT use the winners of the mid-term validation grid (`results/classification/best_params.json`) |
| Test set | scored once per model and feature set; never used for any choice |
| Threshold | 0.5 on P(late) for every model |
| Hardware | one laptop: Intel i5-1135G7 (4 cores / 8 threads), 15.7 GB RAM, Windows 11; Spark `local[*]`, PyTorch CPU with 4 threads |

## 5. Models

All nine solve the same task on the same rows and feature vectors.

| Model | Framework | Settings |
|---|---|---|
| Logistic regression | PySpark MLlib `LogisticRegression` | elastic net, regParam 0.01, elasticNetParam 0.5, maxIter 100 |
| Random forest | PySpark MLlib `RandomForestClassifier` | 150 trees, maxDepth 10, seed 42 |
| Gradient boosting | PySpark MLlib `GBTClassifier` | maxDepth 5, stepSize 0.1, ≤ 100 trees, early stopping on validation (`validationTol` 1e-4; the default 0.01 stopped after one tree) |
| LightGBM | PySpark + SynapseML `LightGBMClassifier` (`synapseml_2.13:1.1.3-spark4.1`) | 31 leaves, learning rate 0.05, ≤ 500 rounds, early stopping 25 rounds on validation |
| LSTM, CNN, encoder-only, decoder-only, encoder-decoder transformer | PyTorch (CPU) | see [`src/models/deep/README.md`](../src/models/deep/README.md) |

**LightGBM on Spark.** SynapseML runs one LightGBM worker inside each Spark task; the workers
exchange histograms over sockets (data-parallel training) and the model is returned as a Spark ML
model. It is not the standalone `lightgbm` Python package. SynapseML publishes Spark 4 builds only for
Spark 4.0 and 4.1, which is why PySpark is pinned to 4.1.4.

**Deep models on tabular rows.** A row has no time order. The standardised feature vector is cut
into tokens of 16 values (zero-padded), each projected to 64 dimensions with a learned position
embedding. The token order is fixed but arbitrary; this limits what the LSTM and CNN can exploit.
Loss: binary cross-entropy on one logit. Optimiser: AdamW (lr 1e-3, weight decay 1e-4), batch 512,
≤ 20 epochs.

**Learning-rate schedule and overfitting stop.** After each epoch the validation loss is computed.
`ReduceLROnPlateau` (PyTorch `patience=1`) halves the learning rate once the validation loss has
gone 2 epochs in a row without improving by at least 1e-4 (floor 1e-5). `EarlyStopping` stops
training once the validation loss has not improved for 4 epochs. In most runs the training loss is
still falling at that point, so the network has started to fit noise in the training rows
(overfitting); in one run (LSTM on block PCA, section 7.2) both losses had all but stalled. The weights of
the best validation epoch are then restored. Because the rate is halved after the 2nd such epoch and
training stops after the 4th, every network gets at least two epochs at the reduced rate before it
is stopped. Training loss, validation loss and learning rate are logged per epoch. These values are
standard defaults; none was tuned on the test set. They were added after the first full run (with
plain early stopping, patience 3), and all 15 network runs were repeated with them (section 7.5).

## 6. Big Data Analytics algorithm: PCA, and the adaptation

**Choice.** Of the course algorithms, LSH targets similarity search, and PageRank and community
detection need a graph; this task is per-order classification with no links between orders. Our
feature space, in contrast, has many redundant one-hot columns (every country lies in one region and
one market; every category in one department), which is the setting dimensionality reduction is for.

**Principle.** For standardised training rows X (n × D): covariance Σ = XᵀX / (n − 1),
eigen-decomposition Σ = V Λ Vᵀ, projection Z = X Vₖ onto the first k eigenvectors. k is the smallest
value with (λ₁ + … + λₖ) / Σλ ≥ 0.95.

**Spark implementation.** `pyspark.ml.feature.PCA`: one distributed pass over the rows computes the
D × D covariance (O(n·D²) work spread over the executors); the small matrix is then decomposed on the
driver (O(D³), once). The explained variance of every k comes from one fit with k = D.

**Global PCA (the textbook use).** PCA over the whole standardised vector. Spark's PCA does not centre
the data, so the scaler centres it first (`withMean=True`); PCA is fitted on training rows only.

**Block PCA (our adaptation).** PCA is unsupervised: it keeps variance, not predictive signal. After
standardising, every column has unit variance, so shipping mode (the strongest signal, see
DATA_PROFILE.md) is only three of D equal columns and a global PCA can mix it into components
dominated by geography. Block PCA uses the known structure of this data instead:

1. `VectorSlicer` splits the vector into the one-hot columns of the redundant hierarchies
   (`PCA_BLOCK`: market, order region, order country, customer state, department, category) and the
   rest (shipping mode, payment type, segment, all numeric columns).
2. PCA with the same 95% rule is fitted on the block only (training rows).
3. `VectorAssembler` joins the untouched columns and the block's components.

The adaptation was motivated by the data profile; its only setting (the 95% rule) is the same as for
global PCA, and nothing was tuned on the test set. It is evaluated by training all nine models on all
three feature sets (section 7).

**Cost and limits.** Memory O(D²) on the driver, fine for D in the hundreds; for very wide data a
randomised or distributed SVD would be needed. PCA is linear and unsupervised, and the components
are no longer interpretable as single columns.

## 7. Results

Source: `results/final/final_results.csv` (27 model runs plus 2 references), `run_info.json`
(sizes, timings, environment), logs `logs/final_pipeline.log` (full run, finished 2026-12-19 16:32,
7,395 s), `logs/final_pipeline_spark_rerun.log` (Spark timings, section 7.4) and
`logs/final_pipeline_deep_rerun.log` (the five networks with the learning-rate schedule, finished
2026-12-19 19:41, 8,831 s; section 7.5). All numbers below are on the **test set** (36,349 rows, scored once) unless marked
"Val.". Threshold 0.5 for accuracy, precision, recall and F1.

**Sizes.** One-hot + scaling: 331 features. Global PCA at 95% variance: k = 253 (fit 17–20 s). Block PCA:
302 block columns → 241 components, plus 29 untouched columns = 270 features (fit 13 s).

### 7.1 Full feature set (Q1)

| Model | Framework | Accuracy | Precision | Recall | F1 | ROC-AUC | Val. ROC-AUC | Train s |
|---|---|---|---|---|---|---|---|---|
| Logistic regression | PySpark MLlib | 0.7026 | 0.8409 | 0.5650 | 0.6759 | 0.7433 | 0.7367 | 30.3 |
| Random forest | PySpark MLlib | 0.7145 | 0.8569 | 0.5761 | 0.6890 | 0.7449 | 0.7400 | 65.2 |
| Gradient boosting (GBT) | PySpark MLlib | 0.7137 | 0.8536 | 0.5775 | 0.6889 | 0.7695 | 0.7614 | 47.4 |
| **LightGBM** | PySpark + SynapseML | 0.7144 | 0.8562 | 0.5765 | 0.6891 | **0.7710** | **0.7631** | **11.7** |
| LSTM | PyTorch | 0.7140 | 0.8547 | 0.5771 | 0.6890 | 0.7668 | 0.7600 | 185.2 |
| CNN | PyTorch | 0.7123 | 0.8437 | 0.5840 | **0.6902** | 0.7651 | 0.7593 | 158.0 |
| Encoder-only transformer | PyTorch | 0.7128 | 0.8548 | 0.5744 | 0.6871 | 0.7659 | 0.7609 | 962.4 |
| Decoder-only transformer | PyTorch | 0.7143 | 0.8569 | 0.5757 | 0.6887 | 0.7701 | 0.7587 | 1156.1 |
| Encoder-decoder transformer | PyTorch | 0.7129 | 0.8555 | 0.5739 | 0.6869 | 0.7659 | 0.7603 | 781.3 |
| Shipping-mode rule | reference | 0.6907 | 0.8485 | 0.5315 | 0.6536 | 0.7248 | – | – |
| Majority class | reference | 0.5489 | 0.5489 | 1.0000 | 0.7088 | 0.5000 | – | – |

- LightGBM ranks first (ROC-AUC 0.7710), +0.046 over the shipping-mode rule; it is also the fastest.
- Two tiers: LR and RF at 0.743–0.745; GBT, LightGBM and all five networks at 0.765–0.771.
- The best network (decoder-only, 0.7701) ties LightGBM; the five networks average 649 s of training,
  56× LightGBM. F1 is nearly flat across the top tier (0.687–0.690; CNN highest at 0.6902).
- Every model has high precision (≈ 0.85) and low recall (≈ 0.57) at threshold 0.5: it flags fewer
  orders than are late. The majority-class F1 (0.709) is above every model's F1 only because it
  predicts "late" for everything (recall 1.0); its ROC-AUC is 0.5.
- Validation AUC is on average 0.007 below the test AUC and shows the same two tiers; within the
  top tier the order differs (decoder-only is second on test, seventh on validation).

### 7.2 Feature sets: PCA and its adaptation (Q2)

| Model | ROC-AUC full (331) | Global PCA (253) | Δ | Block PCA (270) | Δ | F1 full | F1 global | F1 block | s full | s global | s block |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Logistic regression | 0.7433 | 0.7354 | -0.0079 | 0.7433 | +0.0000 | 0.6759 | 0.6673 | 0.6757 | 30 | 7 | 58 |
| Random forest | 0.7449 | 0.7330 | -0.0119 | 0.7389 | -0.0060 | 0.6890 | 0.6754 | 0.6877 | 65 | 158 | 140 |
| Gradient boosting (GBT) | 0.7695 | 0.7434 | -0.0261 | 0.7658 | -0.0037 | 0.6889 | 0.6735 | 0.6899 | 47 | 59 | 43 |
| LightGBM | 0.7710 | 0.7503 | -0.0207 | 0.7664 | -0.0046 | 0.6891 | 0.6768 | 0.6885 | 12 | 18 | 17 |
| LSTM | 0.7668 | 0.7425 | -0.0243 | 0.6995 | -0.0673 | 0.6890 | 0.6783 | 0.6624 | 185 | 75 | 71 |
| CNN | 0.7651 | 0.7458 | -0.0193 | 0.7641 | -0.0010 | 0.6902 | 0.6755 | 0.6879 | 158 | 72 | 93 |
| Encoder-only transformer | 0.7659 | 0.7528 | -0.0131 | 0.7671 | +0.0012 | 0.6871 | 0.6766 | 0.6871 | 962 | 835 | 830 |
| Decoder-only transformer | 0.7701 | 0.7538 | -0.0163 | 0.7659 | -0.0042 | 0.6887 | 0.6765 | 0.6883 | 1156 | 864 | 1013 |
| Encoder-decoder transformer | 0.7659 | 0.7552 | -0.0107 | 0.7679 | +0.0020 | 0.6869 | 0.6767 | 0.6876 | 781 | 874 | 648 |

- **Global PCA** lowered ROC-AUC for all nine models, by 0.008 to 0.026 (mean −0.017); the boosted
  trees lost most.
- **Block PCA** stayed within 0.006 of the full feature set for 8 of 9 models (median −0.004; two slightly
  above, one equal), with 18% fewer features.
- **The exception is the LSTM on block PCA** (−0.067). Its validation loss stopped at about 0.604
  after three epochs (the other networks reached about 0.535), and its validation AUC (0.6945) is as
  low as its test AUC, so this is a failed training run, not a test-set effect. Its training loss
  also stalled (about 0.598), so the network is stuck rather than overfitting; halving the learning
  rate (section 7.5) did not free it, and it ended with exactly the same result (best epoch 3). It is
  not re-run with other settings: changing them until it looked better would be selecting on the
  test set. With one seed per
  network we cannot say whether it is bad luck or a real weakness of this model on these features.
  Because of it the block-PCA *mean* change is −0.009.
- **Training time** does not reliably drop with PCA. With global PCA the three tree models train
  slower (dense components replace sparse one-hot columns); LR and the networks change mostly with
  the number of iterations or epochs before convergence or early stopping.

### 7.3 Mid-term vs final

The mid-term numbers come from a **time-based split** (test ≥ July 2017); the final ones from the
**random order-grouped split** above. These are different test rows, so the comparison is a
consistency check only.

| Test ROC-AUC | Mid-term (time split) | Final (random split, full features) |
|---|---|---|
| Shipping-mode rule | 0.7341 | 0.7248 |
| Logistic regression | 0.7523 | 0.7433 |
| Random forest | 0.7826 | 0.7449 |
| Gradient boosting | 0.7752 | 0.7695 |
| LightGBM | 0.7758 (from `logs/baselines_docker.log`) | 0.7710 |

The gain of the best model over the rule is similar (+0.048 vs +0.046) and logistic regression is
last on both. The order at the top changes: random forest led at mid-term and is third now. Its
settings (150 trees, depth 10) were chosen on the time-split validation set and were not re-tuned.

### 7.4 Timing and reproducibility

The four Spark models were re-run on an otherwise idle machine
(`--models logistic_regression random_forest gbt lightgbm`, log `logs/final_pipeline_spark_rerun.log`),
because other work ran during the Spark stage of the full run. All test and validation metrics of the
12 Spark runs were **identical to four decimals** in both runs (as were the GBT tree counts and
LightGBM best iterations); only the times changed, and the reported Spark times are from the idle
re-run. The network times are from the schedule re-run (section 7.5), which ran on an otherwise idle
machine; they are longer than in the full run mainly because the networks now train more epochs at
the reduced rate. `run_info.json` records the full run under `total_seconds` and both re-runs under
`reruns`; its `torch_cfg` is the configuration of the networks reported here.

### 7.5 Effect of the learning-rate schedule

The schedule and the explicit overfitting stop (section 5) were added after the full run, and all
15 network runs were repeated with them; nothing else changed (same split, seed, features and
architectures; the Spark rows are untouched). Before/after, judged on the **validation** slice:

| Network | Feature set | Val. ROC-AUC before | after | Test ROC-AUC before | after | Best epoch / epochs run |
|---|---|---|---|---|---|---|
| LSTM | full | 0.7581 | 0.7600 | 0.7655 | 0.7668 | 13 / 17 |
| CNN | full | 0.7597 | 0.7593 | 0.7646 | 0.7651 | 13 / 17 |
| Encoder-only | full | 0.7609 | 0.7609 | 0.7659 | 0.7659 | 7 / 11 |
| Decoder-only | full | 0.7571 | 0.7587 | 0.7700 | 0.7701 | 10 / 14 |
| Encoder-decoder | full | 0.7603 | 0.7603 | 0.7659 | 0.7659 | 5 / 9 |
| LSTM | global PCA | 0.7411 | 0.7411 | 0.7425 | 0.7425 | 5 / 9 |
| CNN | global PCA | 0.7423 | 0.7420 | 0.7463 | 0.7458 | 6 / 10 |
| Encoder-only | global PCA | 0.7508 | 0.7507 | 0.7534 | 0.7528 | 10 / 14 |
| Decoder-only | global PCA | 0.7486 | 0.7493 | 0.7558 | 0.7538 | 10 / 14 |
| Encoder-decoder | global PCA | 0.7498 | 0.7493 | 0.7577 | 0.7552 | 8 / 12 |
| LSTM | block PCA | 0.6945 | 0.6945 | 0.6995 | 0.6995 | 3 / 7 |
| CNN | block PCA | 0.7575 | 0.7575 | 0.7641 | 0.7641 | 6 / 10 |
| Encoder-only | block PCA | 0.7560 | 0.7588 | 0.7688 | 0.7671 | 7 / 11 |
| Decoder-only | block PCA | 0.7563 | 0.7576 | 0.7683 | 0.7659 | 10 / 14 |
| Encoder-decoder | block PCA | 0.7594 | 0.7594 | 0.7679 | 0.7679 | 4 / 8 |

- **The effect is negligible.** Mean change +0.0005 validation ROC-AUC and −0.0005 test ROC-AUC;
  every change is within ±0.003. No conclusion about the model families changes: the same two tiers,
  LightGBM still first, decoder-only still the best network, block PCA still within 0.006 for 8 of 9.
- **Six runs are identical to four decimals on every test and validation metric** (encoder-only
  and encoder-decoder on full features, LSTM on global PCA, and LSTM, CNN and encoder-decoder on
  block PCA). In these runs the best epoch came before the first rate cut, and the old patience-3
  stop also restored that epoch, so the same weights were selected. This doubles as a
  reproducibility check for the networks: with the same seed and the same updates they give the
  same result.
- **Every network now stops early**, 4 epochs after its best validation epoch; no run reached the
  20-epoch limit. In every run the training loss kept falling after the best epoch while the
  validation loss did not, the overfitting the stop is meant to catch. For the LSTM on block PCA it
  fell only from 0.602 to 0.598, at a level the other networks pass in their first epochs, so that
  network is stuck rather than overfitting (section 7.2).
- The cost is training time. Runs whose best epoch did not move train exactly one epoch more (stop
  patience 4 instead of 3). Where the lower rate found a later best epoch, runs are up to 7 epochs
  longer (CNN on full features: 10 → 17). Two runs (encoder-decoder on global PCA, encoder-only on
  block PCA) stopped 2 epochs earlier: the rate cut changed their path and the later improvement of
  the old run did not occur.

### 7.6 Rolling-window features (extra run, `--rolling`)

Six rolling-window order-volume features, computed by `add_order_volume_features` in
`src/features/base.py`: for every order, the number of orders placed in the 1 and 7 days before
it, overall, with the same shipping mode and in the same market. The Spark window is
`rangeBetween(-days*86400, -1)` over the order time (UTC seconds), so it ends one second before the
order and never counts it; only order times are used, never labels. The six columns are
standardised on training rows and appended to the full vector (331 + 6 = 337). Same rows, split and
preprocessing as the main run (checked: `same_split_as_main_run` in `rolling_run_info.json`).
Unit test: `tests/test_rolling_features.py` (hand-counted).

| Model | Full (331) | + Rolling (337) | Change |
|---|---|---|---|
| Logistic regression | 0.7433 | 0.7435 | +0.0002 |
| Random forest | 0.7449 | 0.7429 | −0.0020 |
| GBT | 0.7695 | 0.7688 | −0.0007 |
| LightGBM | 0.7710 | 0.7678 | −0.0032 |
| LSTM | 0.7668 | 0.7526 | −0.0142 |
| CNN | 0.7651 | 0.7658 | +0.0007 |
| Encoder-only | 0.7659 | 0.7689 | +0.0030 |
| Decoder-only | 0.7701 | 0.7697 | −0.0004 |
| Encoder-decoder | 0.7659 | 0.7681 | +0.0022 |

- **No real gain.** Eight of nine models move by at most 0.003; four go up, five down. The LSTM drop
  (−0.014) is an early-stopped run (best epoch 5, validation ROC-AUC 0.749), the same fragility as
  on block PCA.
- **Why:** orders arrive at an even rate (training rows: about 57 orders a day, standard deviation
  4), so the overall and same-market counts are unrelated to lateness (|r| ≤ 0.005). The same-mode
  counts correlate at −0.38, but only because they encode the shipping mode, which is already a
  feature. The main results therefore keep the 24 original features.

### 7.7 Why random forest dropped from the mid-term (diagnostic)

At mid-term random forest was the best PySpark model (time split 0.7826; random split 0.7629). In
the final run it scores 0.7449, while GBT and logistic regression did not drop. The difference is
the encoding: mid-term trees got 24 columns with indexed categoricals; the final pipeline gives all
nine models one 331-column one-hot vector, and random forest samples only about √p columns per
split. A one-off diagnostic (not saved in `results/`) trained the same random forest (150 trees,
depth 10, seed 42) on the final 72/8/20 split with the mid-term encoding (24 indexed columns,
maxBins 163): **test ROC-AUC 0.7657** (accuracy 0.7146, F1 0.6891) against 0.7449 with one-hot.
Its top features were shipping_mode_idx (0.446) and scheduled_shipping_days (0.341).

## 8. Reproduce

```bash
.venv/Scripts/python -m pytest -q                                   # unit tests (incl. the metric function)
.venv/Scripts/python scripts/final_pipeline.py                      # full run, about 3 h on the laptop above
.venv/Scripts/python scripts/final_pipeline.py --report --deck C:/Users/<you>/Downloads/Project_Final_Update.pptx
```

The split is a deterministic hash, Spark models are seeded, and PyTorch uses a fixed seed and a fixed
shuffling generator, so metrics should repeat across runs on the same machine. This was checked for
the four Spark models (section 7.4: identical in two runs) and, indirectly, for the networks: the
six network runs whose training path the schedule did not change gave identical results
(section 7.5). Training
times vary with machine load.
