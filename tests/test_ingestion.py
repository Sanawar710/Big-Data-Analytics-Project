"""clean_raw: renames, drops PII/duplicates, trims strings, parses timestamps, builds the product dim."""
import datetime as dt

import pytest
from pyspark.sql.types import DoubleType, IntegerType

from src.ingestion.clean import DROPPED, RAW_SCHEMA, check_product_dimension, clean_raw

FMT = "M/d/yyyy H:mm"


def _raw_row(**overrides):
    """One raw record with a plausible default for every one of the 53 columns."""
    row = {}
    for f in RAW_SCHEMA.fields:
        if isinstance(f.dataType, IntegerType):
            row[f.name] = 1
        elif isinstance(f.dataType, DoubleType):
            row[f.name] = 1.0
        else:
            row[f.name] = "x"
    row.update({"order date (DateOrders)": "1/31/2018 22:56", "shipping date (DateOrders)": "2/3/2018 22:56",
                "Product Name": "Smart watch ", "Customer Email": "XXXXXXXXX"})
    row.update(overrides)
    return tuple(row[f.name] for f in RAW_SCHEMA.fields)


def test_clean_raw_columns_and_types(spark):
    raw = spark.createDataFrame([_raw_row()], RAW_SCHEMA)
    fact, dim = clean_raw(raw, FMT)
    r = fact.first()

    # Timestamps parsed exactly as written (TIMESTAMP_NTZ: no time-zone shift).
    assert r["order_ts"] == dt.datetime(2018, 1, 31, 22, 56)
    assert r["shipping_ts"] == dt.datetime(2018, 2, 3, 22, 56)
    assert (r["order_year"], r["order_month"], r["order_date"]) == (2018, 1, dt.date(2018, 1, 31))

    # PII / duplicate raw columns are gone; product attributes moved to the dimension.
    assert not set(DROPPED) & set(fact.columns)
    assert "customer_email" not in fact.columns and "product_name" not in fact.columns
    assert "product_id" in fact.columns
    # Strings are trimmed ("Smart watch " -> "Smart watch").
    assert dim.first()["product_name"] == "Smart watch"


def test_unparseable_timestamp_becomes_null_not_error(spark):
    raw = spark.createDataFrame([_raw_row(**{"order date (DateOrders)": "not a date"})], RAW_SCHEMA)
    fact, _ = clean_raw(raw, FMT)
    assert fact.first()["order_ts"] is None   # ingest() counts these and aborts


def test_product_dimension_must_be_unique(spark):
    ok = spark.createDataFrame([_raw_row(), _raw_row()], RAW_SCHEMA)  # same product twice -> 1 dim row
    assert check_product_dimension(clean_raw(ok, FMT)[1]) == 1
    bad = spark.createDataFrame([_raw_row(), _raw_row(**{"Category Name": "other"})], RAW_SCHEMA)
    with pytest.raises(ValueError):
        check_product_dimension(clean_raw(bad, FMT)[1])
