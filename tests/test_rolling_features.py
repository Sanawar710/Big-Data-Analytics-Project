"""add_order_volume_features(): rolling-window order counts used by the final pipeline.

Hand-counted on five orders: each count covers only orders placed BEFORE the order (never the
order itself), within 1 or 7 days, overall or with the same shipping mode / market, and every
item row of an order gets the order's value.
"""
from datetime import datetime

from src.features.base import ORDER_VOLUME_WINDOWS, add_order_volume_features

ROWS = [  # order_id, order_ts, shipping_mode, market (order 1 has two item rows)
    (1, datetime(2016, 1, 1, 10, 0), "Standard Class", "Europe"),
    (1, datetime(2016, 1, 1, 10, 0), "Standard Class", "Europe"),
    (2, datetime(2016, 1, 1, 22, 0), "First Class", "Europe"),
    (3, datetime(2016, 1, 2, 9, 0), "Standard Class", "LATAM"),
    (4, datetime(2016, 1, 2, 10, 0), "Standard Class", "Europe"),  # exactly 24 h after order 1
    (5, datetime(2016, 1, 8, 9, 0), "Standard Class", "Europe"),  # 6-7 days after orders 1-4
]


def _features(spark):
    df = spark.createDataFrame(ROWS, "order_id int, order_ts timestamp, shipping_mode string, market string")
    return add_order_volume_features(df)


def test_counts_by_hand(spark):
    got = {r["order_id"]: r for r in _features(spark).dropDuplicates(["order_id"]).collect()}
    expect = {  # 1d, 7d, 1d same mode, 7d same mode, 1d same market, 7d same market
        1: (0, 0, 0, 0, 0, 0),
        2: (1, 1, 0, 0, 1, 1),   # order 1 earlier the same day; different mode
        3: (2, 2, 1, 1, 0, 0),   # orders 1 and 2; only order 1 is Standard Class; first LATAM order
        4: (3, 3, 2, 2, 2, 2),   # order 1 is exactly 24 h back, so it is still inside the 1-day window
        5: (0, 4, 0, 3, 0, 3),   # nothing in the last day; orders 1-4 within 7 days
    }
    for oid, values in expect.items():
        assert tuple(int(got[oid][c]) for c in ORDER_VOLUME_WINDOWS) == values, oid


def test_every_item_row_kept_and_filled(spark):
    out = _features(spark)
    assert out.count() == len(ROWS)
    rows = out.where("order_id = 1").collect()
    assert len(rows) == 2 and all(r["roll_orders_7d"] == 0 for r in rows)
    assert out.where(" OR ".join(f"{c} IS NULL" for c in ORDER_VOLUME_WINDOWS)).count() == 0
