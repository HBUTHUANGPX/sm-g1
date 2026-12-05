import pytest

from supermimic.evaluation import metrics


def test_metric_mean_preserves_sum_order_and_distinguishes_boolean_rates():
    rows = [
        {"value": 1e16, "completed": True},
        {"value": -1e16, "completed": False},
        {"value": 1.0, "completed": True},
    ]
    assert metrics.mean_metric(rows, "value") == 1.0 / 3.0
    assert metrics.mean_metric(rows, "completed", cast=bool) == 2.0 / 3.0
    with pytest.raises(KeyError):
        metrics.mean_metric(rows, "missing")
