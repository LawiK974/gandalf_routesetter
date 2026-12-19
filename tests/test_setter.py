import random

import pytest
from scipy.stats import norm

from moonboard import commons, setter


def test_get_weight_gaussian_matches_scipy_pdf():
    mu = (setter.ENVERGURE - 22) / 2
    sigma = mu / 2
    assert setter.get_weight_gaussian(100.0) == pytest.approx(norm.pdf(100.0, loc=mu, scale=sigma))


def test_get_weight_gaussian_peaks_at_mu():
    mu = (setter.ENVERGURE - 22) / 2
    assert setter.get_weight_gaussian(mu) > setter.get_weight_gaussian(mu + 100)


@pytest.fixture(scope="module")
def holds_data():
    return commons.load_holds_data("2019")


def test_get_boulder_returns_unique_hold_names(holds_data):
    random.seed(42)
    boulder = setter.get_boulder(span=170, version="2019")
    assert len(boulder) >= 2
    assert all(h in holds_data for h in boulder)
    assert len(boulder) == len(set(boulder))


def test_get_boulder_moves_upward_and_respects_span(holds_data):
    random.seed(7)
    boulder = setter.get_boulder(span=170, version="2019")
    rows = [commons.hold_name_to_pos(h)[0] for h in boulder]
    assert rows == sorted(rows)
    for prev, nxt in zip(boulder, boulder[1:]):
        assert commons.get_distance(prev, nxt) < 170 - 22


def test_get_boulder_filters_by_hold_types(holds_data):
    random.seed(1)
    boulder = setter.get_boulder(span=170, hold_types=["jug"], version="2019")
    assert boulder
    assert all(holds_data[h]["type"] == "jug" for h in boulder)


def test_get_boulder_with_sparse_hold_types():
    # jug holds are sparse: rows without any jug must be skipped, not crash
    random.seed(7)
    boulder = setter.get_boulder(span=170, hold_types=["jug"], version="2019")
    assert boulder


def test_get_next_hold_stops_at_top_row(holds_data):
    result = setter.get_next_hold(previous=(commons.SIZE[0] - 1, 0), span=170, holds_data=holds_data)
    assert result == []


def test_get_next_hold_picks_a_hold_above_previous(holds_data):
    random.seed(3)
    result = setter.get_next_hold(previous=(2, 3), span=170, holds_data=holds_data)
    assert result
    # get_next_hold returns board positions (row, col), not hold names
    assert result[0][0] > 2