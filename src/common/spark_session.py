"""The only place a SparkSession is built.

All entry points call `get_spark(cfg)`. Settings come from the `spark:` block of
configs/config.yaml; callers may override master / shuffle partitions (used by
the scalability benchmark) and opt in to the SynapseML jar (LightGBM and
IsolationForest only, since resolving the jar adds start-up time).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

from pyspark.sql import SparkSession

from src.common.logging_utils import get_logger

log = get_logger(__name__)


def _configure_windows_hadoop(spark_cfg: dict[str, Any]) -> None:
    """On Windows, Spark needs winutils.exe + hadoop.dll to write files (Parquet).

    Must run before the first SparkSession in the process starts the JVM, because
    the JVM reads HADOOP_HOME / PATH only at launch.
    """
    if os.name != "nt":
        return
    home = os.environ.get("HADOOP_HOME") or spark_cfg.get("hadoop_home")
    if not home:
        log.warning("HADOOP_HOME is not set: reading works, but Parquet writes will fail on Windows.")
        return
    bin_dir = Path(home) / "bin"
    if not (bin_dir / "winutils.exe").exists():
        log.warning("winutils.exe not found in %s: Parquet writes will fail on Windows. "
                    "Install winutils.exe + hadoop.dll (Hadoop 3.4.x build) there.", bin_dir)
        return
    os.environ["HADOOP_HOME"] = str(Path(home))
    # hadoop.dll is loaded through PATH (java.library.path on Windows).
    if str(bin_dir) not in os.environ.get("PATH", ""):
        os.environ["PATH"] = str(bin_dir) + os.pathsep + os.environ.get("PATH", "")


def get_spark(
    cfg: dict[str, Any],
    app_suffix: str = "",
    master: str | None = None,
    shuffle_partitions: int | None = None,
    with_synapseml: bool = False,
) -> SparkSession:
    sc = cfg["spark"]

    # Make Spark's Python workers use the same interpreter as the driver
    # (on Windows several Pythons are often on PATH; a mismatch breaks UDFs/pickling).
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)
    _configure_windows_hadoop(sc)

    builder = (
        SparkSession.builder.appName(sc["app_name"] + (f"-{app_suffix}" if app_suffix else ""))
        .master(master or sc["master"])
        .config("spark.driver.memory", sc["driver_memory"])
        .config("spark.sql.shuffle.partitions", str(shuffle_partitions or sc["shuffle_partitions"]))
    )
    for key, value in (sc.get("extra_conf") or {}).items():
        builder = builder.config(key, str(value))

    if with_synapseml:
        # Ivy downloads the jar (and its Python package, bundled inside the jar) on first use.
        builder = (
            builder.config("spark.jars.packages", sc["synapseml_package"])
            .config("spark.jars.repositories", sc["synapseml_repository"])
        )

    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    log.info("Spark session ready: %s", describe_environment(spark))
    return spark


def describe_environment(spark: SparkSession) -> dict[str, str]:
    """Versions reported in docs/context.txt and stored with every results file."""
    jvm = spark.sparkContext._jvm
    return {
        "python": sys.version.split()[0],
        "spark": spark.version,
        "scala": jvm.scala.util.Properties.versionNumberString(),
        "java": jvm.System.getProperty("java.version"),
        "hadoop_client": jvm.org.apache.hadoop.util.VersionInfo.getVersion(),
        "master": spark.sparkContext.master,
        "default_parallelism": str(spark.sparkContext.defaultParallelism),
        "shuffle_partitions": spark.conf.get("spark.sql.shuffle.partitions"),
    }
