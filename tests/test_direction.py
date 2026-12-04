import pytest

from data.preprocess.direction import DIRECTION_CASES, normalize_direction, self_test


@pytest.mark.parametrize("raw, expected", list(DIRECTION_CASES.items()))
def test_normalize_direction(raw, expected):
    assert normalize_direction(raw) == expected


def test_self_test_passes():
    self_test()
