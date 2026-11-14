import pytest

from crop_reco.validation import validate

OK = dict(N=90, P=42, K=43, temperature=20.9, humidity=82, ph=6.5, rainfall=203)


def test_valid_payload():
    clean, errors = validate(OK)
    assert errors == [] and clean["N"] == 90.0


@pytest.mark.parametrize("field,value", [("ph", 15), ("humidity", -1), ("N", "90"), ("K", True),
                                          ("temperature", float("nan")), ("rainfall", None)])
def test_bad_values_rejected(field, value):
    _, errors = validate({**OK, field: value})
    assert errors and field in errors[0]


def test_missing_field_and_non_object():
    bad = {k: v for k, v in OK.items() if k != "ph"}
    assert "missing field: ph" in validate(bad)[1]
    assert validate([1, 2])[1] == ["request body must be a JSON object"]
