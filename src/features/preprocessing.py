"""Shared Spark ML preprocessing.

The same fitted stages transform train, validation and test (and would transform
new orders at inference), so preprocessing can never differ between them.

Two encodings:
  'onehot' - StringIndexer -> OneHotEncoder -> VectorAssembler (-> StandardScaler)
             for linear models (LR, GLR) and distance-based methods (KMeans).
  'index'  - StringIndexer -> VectorAssembler, for tree models. The indexer attaches
             "nominal" metadata, so RF/GBT split on categories as sets (no fake order)
             and LightGBM receives the categorical slot indexes explicitly.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from typing import Union

from pyspark.ml import Estimator, Pipeline, PipelineModel, Transformer
from pyspark.ml.feature import OneHotEncoder, StandardScaler, StringIndexer, VectorAssembler
from pyspark.sql import DataFrame
from pyspark.sql import functions as F

# pyspark only defines PipelineStage in its type stubs (not importable at runtime).
PipelineStage = Union[Estimator, Transformer]


@dataclass(frozen=True)
class FeatureSpec:
    categorical: list[str] = field(default_factory=list)
    numeric: list[str] = field(default_factory=list)

    @property
    def all(self) -> list[str]:
        return list(self.categorical) + list(self.numeric)

    def plus(self, categorical: list[str] | None = None, numeric: list[str] | None = None) -> "FeatureSpec":
        return FeatureSpec(list(self.categorical) + list(categorical or []), list(self.numeric) + list(numeric or []))

    def without(self, cols: list[str]) -> "FeatureSpec":
        return FeatureSpec([c for c in self.categorical if c not in cols], [c for c in self.numeric if c not in cols])


def build_preprocessing_stages(spec: FeatureSpec, encoding: str, scale: bool = False,
                               output_col: str = "features") -> list[PipelineStage]:
    if encoding not in ("onehot", "index"):
        raise ValueError("encoding must be 'onehot' or 'index'")
    stages: list[PipelineStage] = []
    idx_cols = [f"{c}_idx" for c in spec.categorical]
    vector_inputs = idx_cols
    if spec.categorical:
        # handleInvalid='keep': a category never seen in training gets its own extra
        # index instead of crashing (e.g. a region that first appears in the test months).
        stages.append(StringIndexer(inputCols=list(spec.categorical), outputCols=idx_cols,
                                    handleInvalid="keep", stringOrderType="frequencyDesc"))
    if encoding == "onehot" and spec.categorical:
        ohe_cols = [f"{c}_ohe" for c in spec.categorical]
        stages.append(OneHotEncoder(inputCols=idx_cols, outputCols=ohe_cols, handleInvalid="keep", dropLast=True))
        vector_inputs = ohe_cols
    assembled = f"{output_col}_raw" if scale else output_col
    # handleInvalid='error': a NULL numeric feature is a bug upstream; fail loudly.
    stages.append(VectorAssembler(inputCols=vector_inputs + list(spec.numeric), outputCol=assembled,
                                  handleInvalid="error"))
    if scale:
        # withMean=False keeps one-hot vectors sparse; dividing by std is enough for LR.
        stages.append(StandardScaler(inputCol=assembled, outputCol=output_col, withMean=False, withStd=True))
    return stages


class PreparedSplits:
    """Preprocessing fitted on `train` ONLY, then applied to train / val / test (cached).

    Fitting the indexers/scaler on training rows only means no statistic from the
    validation or test period leaks into the features.
    """

    def __init__(self, spec: FeatureSpec, encoding: str, train: DataFrame, val: DataFrame, test: DataFrame,
                 scale: bool | None = None):
        self.spec, self.encoding = spec, encoding
        scale = (encoding == "onehot") if scale is None else scale
        self.model: PipelineModel = Pipeline(stages=build_preprocessing_stages(spec, encoding, scale=scale)).fit(train)
        self.train, self.val, self.test = (self.model.transform(d).cache() for d in (train, val, test))
        # Slot names live on the assembler output (the scaler drops attribute metadata).
        self.importance_col = "features_raw" if scale else "features"

    def train_val(self) -> DataFrame:
        return self.train.unionByName(self.val)

    def unpersist(self) -> None:
        for d in (self.train, self.val, self.test):
            d.unpersist()


def categorical_slot_indexes(spec: FeatureSpec) -> list[int]:
    """With 'index' encoding the categorical columns are assembled first, so they
    occupy vector slots 0..k-1 (passed to LightGBM as categoricalSlotIndexes)."""
    return list(range(len(spec.categorical)))


def max_bins_for(df: DataFrame, spec: FeatureSpec, floor: int = 32) -> int:
    """RF/GBT need maxBins >= the number of values of every categorical feature
    (+1 for the 'unseen' bucket added by handleInvalid='keep')."""
    if not spec.categorical:
        return floor
    row = df.agg(*[F.countDistinct(c).alias(c) for c in spec.categorical]).first()
    return max(floor, max(row[c] for c in spec.categorical) + 2)


def slot_names(df: DataFrame, vector_col: str) -> list[str]:
    """Human-readable name of each slot of an assembled vector (from ML attribute
    metadata), used to label feature importances / coefficients."""
    meta = df.schema[vector_col].metadata.get("ml_attr", {})
    n = meta.get("num_attrs", 0)
    names = [f"f{i}" for i in range(n)]
    for group in meta.get("attrs", {}).values():
        for attr in group:
            names[attr["idx"]] = attr.get("name", names[attr["idx"]])
    return names
