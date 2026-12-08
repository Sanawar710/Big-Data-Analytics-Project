"""Shared pytest fixtures: one small local SparkSession for the whole test run.

Tests use tiny in-memory DataFrames and never write files, so they run without
the raw data and without winutils.exe on Windows.
"""
import pytest

from src.common.config import load_config
from src.common.spark_session import get_spark


@pytest.fixture(scope="session")
def cfg():
    return load_config()


@pytest.fixture(scope="session")
def spark(cfg):
    session = get_spark(cfg, app_suffix="tests", master="local[2]", shuffle_partitions=2)
    yield session
    session.stop()
