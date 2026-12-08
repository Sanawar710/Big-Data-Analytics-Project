"""The shared preprocessing pipeline: vector shapes, unseen categories, slot metadata."""
import pytest
from pyspark.ml import Pipeline
from pyspark.ml.functions import vector_to_array
from pyspark.sql import functions as F

from src.features.preprocessing import (FeatureSpec, PreparedSplits, build_preprocessing_stages,
                                        categorical_slot_indexes, max_bins_for, slot_names)

SPEC = FeatureSpec(categorical=["mode", "market"], numeric=["price", "qty"])


@pytest.fixture(scope="module")
def frames(spark):
    schema = "mode string, market string, price double, qty int, label double"
    train = spark.createDataFrame([
        ("Standard", "Europe", 10.0, 1, 0.0), ("First", "LATAM", 20.0, 2, 1.0),
        ("Second", "Europe", 30.0, 3, 1.0), ("Standard", "USCA", 40.0, 1, 0.0),
    ], schema)
    test = spark.createDataFrame([("Same Day", "Africa", 15.0, 2, 1.0)], schema)  # unseen categories
    return train, test


def test_index_encoding_has_one_slot_per_column(frames):
    train, test = frames
    model = Pipeline(stages=build_preprocessing_stages(SPEC, "index")).fit(train)
    out = model.transform(test)  # must not fail on unseen categories (handleInvalid='keep')
    size = out.select(F.size(vector_to_array("features"))).first()[0]
    assert size == len(SPEC.categorical) + len(SPEC.numeric)
    assert categorical_slot_indexes(SPEC) == [0, 1]


def test_onehot_scaled_encoding_and_slot_names(frames):
    train, test = frames
    model = Pipeline(stages=build_preprocessing_stages(SPEC, "onehot", scale=True)).fit(train)
    out = model.transform(train)
    sizes = {r[0] for r in out.select(F.size(vector_to_array("features"))).collect()}
    assert len(sizes) == 1                       # every row has the same width
    width = sizes.pop()
    assert width > len(SPEC.numeric)             # one-hot slots + numeric slots
    assert len(slot_names(out, "features_raw")) == width
    assert model.transform(test).count() == 1    # unseen categories handled


def test_prepared_splits_fit_on_train_only(frames):
    train, test = frames
    prep = PreparedSplits(SPEC, "index", train, test, test)
    # 'Same Day' is unseen in train -> mapped to the extra 'unknown' index (= number of train labels = 3).
    assert prep.test.select("mode_idx").first()[0] == 3.0
    prep.unpersist()


def test_max_bins_covers_categories(frames):
    train, _ = frames
    assert max_bins_for(train, SPEC, floor=2) == 3 + 2   # 3 modes / 3 markets (+ unseen bucket + margin)
    assert max_bins_for(train, SPEC) == 32


def test_feature_spec_helpers():
    assert SPEC.all == ["mode", "market", "price", "qty"]
    assert SPEC.without(["market"]).categorical == ["mode"]
    assert SPEC.plus(["x"], ["y"]).all == ["mode", "market", "x", "price", "qty", "y"]
