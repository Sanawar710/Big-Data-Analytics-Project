"""Splits must respect dates, keep whole orders together, and be reproducible."""
from datetime import date, timedelta

import pytest
from pyspark.sql import functions as F

from src.common.splits import random_split_by_group, time_split


@pytest.fixture(scope="module")
def items(spark):
    # 40 orders, 1-3 items each, one date per order spread over 2016-2018, label alternating per order.
    rows = []
    for oid in range(1, 41):
        d = date(2016, 6, 1) + timedelta(days=oid * 15)
        for item in range(1 + oid % 3):
            rows.append((oid, oid * 10 + item, d, float(oid % 2)))
    return spark.createDataFrame(rows, "order_id int, order_item_id int, order_date date, label double")


def _orders(df):
    return {r[0] for r in df.select("order_id").distinct().collect()}


def test_time_split_respects_boundaries(items):
    train, val, test = time_split(items, "2017-01-01", "2017-07-01")
    assert train.agg(F.max("order_date")).first()[0] < date(2017, 1, 1)
    assert val.agg(F.min("order_date")).first()[0] >= date(2017, 1, 1)
    assert val.agg(F.max("order_date")).first()[0] < date(2017, 7, 1)
    assert test.agg(F.min("order_date")).first()[0] >= date(2017, 7, 1)
    assert train.count() + val.count() + test.count() == items.count()


def test_time_split_keeps_orders_together(items):
    train, val, test = time_split(items, "2017-01-01", "2017-07-01")
    a, b, c = _orders(train), _orders(val), _orders(test)
    assert not (a & b) and not (a & c) and not (b & c)


def test_random_split_keeps_orders_together_and_covers_all(items):
    parts = random_split_by_group(items, "order_id", "label", [0.7, 0.15, 0.15], seed=42)
    sets = [_orders(p) for p in parts]
    assert not (sets[0] & sets[1]) and not (sets[0] & sets[2]) and not (sets[1] & sets[2])
    assert sum(p.count() for p in parts) == items.count()
    assert set.union(*sets) == _orders(items)


def test_random_split_is_deterministic(items):
    first = [_orders(p) for p in random_split_by_group(items, "order_id", "label", [0.7, 0.15, 0.15], seed=7)]
    again = [_orders(p) for p in random_split_by_group(items, "order_id", "label", [0.7, 0.15, 0.15], seed=7)]
    other = [_orders(p) for p in random_split_by_group(items, "order_id", "label", [0.7, 0.15, 0.15], seed=8)]
    assert first == again
    assert first != other


def test_random_split_is_stratified(items):
    train, val, test = random_split_by_group(items, "order_id", "label", [0.7, 0.15, 0.15], seed=42)
    # 20 positive and 20 negative orders -> 14 / 3 / 3 of each class (percent_rank cut-offs).
    for part, expected in ((train, 14), (val, 3), (test, 3)):
        per_class = {r[0]: r[1] for r in part.groupBy("label").agg(F.countDistinct("order_id")).collect()}
        assert per_class == {0.0: expected, 1.0: expected}


def test_random_split_rejects_bad_fractions(items):
    with pytest.raises(ValueError):
        random_split_by_group(items, "order_id", "label", [0.8, 0.3, 0.1], seed=1)
