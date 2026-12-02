import pytest
from mimic_baseline.tasks.supermimic.cli.evaluate import validate_results

def test_generic_results_accept_catalog_size_not_forty():
    rows=[dict(name=n,completed=True,normalized_return=.5,steps=5) for n in ("one","two")]
    summary=validate_results({"clips":rows},["one","two"])
    assert summary["clips"]==2 and summary["completion_rate"]==1.

def test_generic_results_reject_duplicate_names():
    row=dict(name="one",completed=True,normalized_return=.5,steps=5)
    with pytest.raises(ValueError):
        validate_results({"clips":[row,row]},["one","two"])
