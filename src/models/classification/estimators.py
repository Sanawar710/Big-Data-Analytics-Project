"""The four required PySpark classifiers.

  logistic_regression  pyspark.ml.classification.LogisticRegression   (one-hot + scaled features)
  random_forest        pyspark.ml.classification.RandomForestClassifier (indexed categoricals)
  gbt                  pyspark.ml.classification.GBTClassifier          (indexed categoricals)
  lightgbm             synapse.ml.lightgbm.LightGBMClassifier            (SynapseML jar, indexed categoricals)

Also used by the fraud module (with weightCol for class weighting).
"""
from __future__ import annotations

from typing import Any, Sequence

from pyspark.ml import Estimator
from pyspark.ml.classification import GBTClassifier, LogisticRegression, RandomForestClassifier

# Which feature encoding each model needs (see src/features/preprocessing.py).
PREP_FOR = {"logistic_regression": "onehot", "random_forest": "index", "gbt": "index", "lightgbm": "index"}
TREE_MODELS = {"random_forest", "gbt"}

SYNAPSEML_HELP = (
    "Could not import synapse.ml.lightgbm. The SynapseML jar must be on the session: run with "
    "get_spark(cfg, with_synapseml=True) (scripts do this automatically when 'lightgbm' is requested) and "
    "make sure the first run can reach https://mmlspark.blob.core.windows.net/maven to download it. "
    "Coordinates are in configs/config.yaml -> spark.synapseml_package."
)


def make_classifier(name: str, params: dict[str, Any], seed: int,
                    categorical_slots: Sequence[int] | None = None,
                    features_col: str = "features", label_col: str = "label") -> Estimator:
    params = dict(params)
    common = {"featuresCol": features_col, "labelCol": label_col}
    if name == "logistic_regression":
        return LogisticRegression(**common, **params)
    if name == "random_forest":
        return RandomForestClassifier(**common, seed=seed, **params)
    if name == "gbt":
        return GBTClassifier(**common, seed=seed, **params)
    if name == "lightgbm":
        try:
            from synapse.ml.lightgbm import LightGBMClassifier  # provided by the SynapseML jar
        except ImportError as exc:
            raise RuntimeError(SYNAPSEML_HELP) from exc
        if categorical_slots:
            params.setdefault("categoricalSlotIndexes", list(categorical_slots))
        return LightGBMClassifier(**common, seed=seed, **params)
    raise ValueError(f"unknown classifier '{name}'")


def feature_importances(name: str, model: Any) -> list[float] | None:
    """Per-slot importance: impurity importance (RF/GBT), gain (LightGBM),
    |coefficient| on standardised features (LR)."""
    if name in TREE_MODELS:
        return list(model.featureImportances.toArray())
    if name == "lightgbm":
        return list(model.getFeatureImportances("gain"))
    if name == "logistic_regression":
        return [abs(c) for c in model.coefficients.toArray()]
    return None
