"""Validate custom EQ data before it reaches interpolation."""

import pytest
from pydantic import ValidationError

from ailed_chess.uci.eq_curve import EQCurve, PRESETS


@pytest.mark.parametrize("field", ["anchors", "bands", "dynamics", "gate", "saturation"])
@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_nonfinite_curve_data_is_rejected(field, value):
    data = PRESETS["human5_symmetric"].model_dump(mode="json")
    if field == "bands":
        data[field][1][0] = value
    else:
        data[field][1] = value
    with pytest.raises(ValidationError, match="finite"):
        EQCurve(**data)


@pytest.mark.parametrize("curve", PRESETS.values(), ids=PRESETS.keys())
def test_presets_round_trip(curve):
    assert EQCurve.model_validate_json(curve.model_dump_json()) == curve
