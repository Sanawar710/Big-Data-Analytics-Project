"""The leakage guard must block target-derived, post-placement and ID columns."""
import pytest

from src.common.config import load_task_config
from src.common.leakage import LeakageError, assert_no_leakage


@pytest.mark.parametrize("bad", ["real_shipping_days", "delivery_status", "order_status", "shipping_ts",
                                 "late_delivery_risk", "delivery_status_idx", "order_status_ohe",
                                 "order_id", "customer_id", "order_profit"])
def test_late_delivery_guard_blocks(bad):
    with pytest.raises(LeakageError):
        assert_no_leakage(["shipping_mode", bad], "late_delivery")


def test_fraud_guard_blocks_late_delivery_label():
    # Every fraud order has late_delivery_risk = 0, so it leaks the fraud label.
    with pytest.raises(LeakageError):
        assert_no_leakage(["payment_type", "late_delivery_risk"], "fraud")


def test_clean_features_pass():
    assert_no_leakage(["shipping_mode", "payment_type", "scheduled_shipping_days", "order_hour"], "late_delivery")


def test_configured_features_pass_the_guard():
    """The feature lists actually shipped in configs/ must be leak-free."""
    cls = load_task_config("classification")
    assert_no_leakage(cls["features"]["categorical"] + cls["features"]["numeric"], "late_delivery")
    fraud = load_task_config("anomaly")
    assert_no_leakage(fraud["features"]["categorical"] + fraud["features"]["numeric"], "fraud")
    assert_no_leakage(fraud["unsupervised_features"]["categorical"] + fraud["unsupervised_features"]["numeric"], "fraud")


def test_explicit_allow_for_labelled_diagnostic_run():
    assert_no_leakage(["shipping_mode", "real_shipping_days"], "late_delivery", allow=["real_shipping_days"])


def test_unknown_task_rejected():
    with pytest.raises(KeyError):
        assert_no_leakage(["x"], "no_such_task")
