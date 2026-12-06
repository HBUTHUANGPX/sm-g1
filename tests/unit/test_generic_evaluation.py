import pytest

from supermimic.evaluation.metrics import validate_results


def test_generic_results_accept_catalog_size_not_forty():
    rows = [dict(name=n, completed=True, normalized_return=0.5, steps=5) for n in ("one", "two")]
    summary = validate_results({"clips": rows}, ["one", "two"])
    assert summary["clips"] == 2 and summary["completion_rate"] == 1.0


def test_generic_results_reject_duplicate_names():
    row = dict(name="one", completed=True, normalized_return=0.5, steps=5)
    with pytest.raises(ValueError):
        validate_results({"clips": [row, row]}, ["one", "two"])


def test_report_denominator_comes_from_catalog():
    from test_evaluation_job import fixtures

    from supermimic.evaluation.reporting import build_report

    results, payloads, identity = fixtures()
    for profile in results:
        payloads[profile]["clips"] = payloads[profile]["clips"][:2]
        names = [row["name"] for row in payloads[profile]["clips"]]
        results[profile]["expected_clips"] = names
        results[profile]["expected_steps"] = {n: results[profile]["expected_steps"][n] for n in names}
    _, report = build_report(results, payloads, identity)
    assert "/40" not in report and "2/2 covered" in report
