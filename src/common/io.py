"""Readers / writers.

The raw CSVs are read exactly once by ingestion (and by the profiler); every
downstream job reads the partitioned Parquet written by ingestion instead.
"""
from __future__ import annotations

from typing import Any

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql.types import StructType

WINDOWS_HADOOP_HELP = (
    "Spark could not write files because Hadoop's Windows binaries are missing.\n"
    "Fix: put winutils.exe and hadoop.dll (Hadoop 3.4.x build) in C:\\hadoop\\bin, then either set the\n"
    "environment variable HADOOP_HOME=C:\\hadoop or set spark.hadoop_home in configs/config.yaml.\n"
    "Start a NEW Python process afterwards (the JVM reads these only at launch)."
)


def read_raw_main(
    spark: SparkSession,
    cfg: dict[str, Any],
    infer_schema: bool = True,
    schema: StructType | None = None,
) -> DataFrame:
    """Read DataCoSupplyChainDataset.csv with the verified Windows-1252 encoding.

    No quoted multi-line fields exist (180,520 physical lines = header + 180,519
    rows), so the faster line-based CSV reader is safe (multiLine=False).

    With an explicit `schema` (ingestion), the header names are validated against the
    schema (enforceSchema=False) and any malformed value aborts the read (FAILFAST),
    so silent type drift cannot happen.
    """
    reader = (
        spark.read.option("header", True)
        .option("encoding", cfg["raw"]["main_encoding"])
        .option("multiLine", False)
    )
    if schema is not None:
        reader = reader.schema(schema).option("enforceSchema", False).option("mode", "FAILFAST")
    else:
        reader = reader.option("inferSchema", infer_schema)
    return reader.csv(cfg["paths"]["raw_main_csv"])


def read_raw_access_logs(spark: SparkSession, cfg: dict[str, Any]) -> DataFrame:
    """Read tokenized_access_logs.csv (web click-stream; ASCII)."""
    return (
        spark.read.option("header", True)
        .option("encoding", cfg["raw"]["aux_encoding"])
        .option("inferSchema", True)
        .csv(cfg["paths"]["raw_access_logs_csv"])
    )


def write_parquet(df: DataFrame, path: str, partition_by: list[str] | None = None, mode: str = "overwrite") -> None:
    """Write Parquet; translate the cryptic Windows/Hadoop failure into an actionable message."""
    writer = df.write.mode(mode)
    if partition_by:
        writer = writer.partitionBy(*partition_by)
    try:
        writer.parquet(path)
    except Exception as exc:  # py4j wraps the Java exception; inspect its text
        text = str(exc)
        if "HADOOP_HOME" in text or "winutils" in text or "NativeIO" in text:
            raise RuntimeError(WINDOWS_HADOOP_HELP) from exc
        raise


def read_parquet(spark: SparkSession, path: str) -> DataFrame:
    return spark.read.parquet(path)
