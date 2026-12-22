import csv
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


def test_tb2_board_config():
    cfg = commons.board_config("tb2")
    assert cfg["rows"] == 35
    assert cfg["cols"] == 33
    # 12 ft panel = 365.76 cm, cell-centered grid
    assert cfg["dx"] == pytest.approx(365.76 / 33)
    assert cfg["dy"] == pytest.approx(365.76 / 35)


def test_tb2_multiletter_hold_name_roundtrip():
    assert commons.get_hold_name((4, 26)) == "AA5"
    assert commons.hold_name_to_pos("AA5") == (4, 26)
    assert commons.col_letters(32) == "AG"
    assert commons.col_index("AG") == 32


@pytest.fixture
def empty_tb2_dataset(tmp_path, monkeypatch):
    # dataset/tb2.csv is being filled by the user: tests must not depend on its state
    csv_path = tmp_path / "tb2.csv"
    csv_path.write_text("X,Y,hold,type,texture,orientation,can_match\n")
    monkeypatch.setitem(commons.HOLDS_EVAL_PATH, "tb2", str(csv_path))


def test_tb2_boulder_generated_on_full_grid(empty_tb2_dataset):
    # tb2 has no hold data yet: generation must work on the full grid
    random.seed(42)
    boulder = setter.get_boulder(span=170, version="tb2")
    assert len(boulder) >= 2
    assert len(boulder) == len(set(boulder))
    cfg = commons.board_config("tb2")
    for h in boulder:
        row, col = commons.hold_name_to_pos(h)
        assert 0 <= row < cfg["rows"]
        assert 0 <= col < cfg["cols"]


def test_tb2_start_holds_in_confirmed_zone(empty_tb2_dataset):
    # confirmed by user: the two starting hands are between rows 7 and 17 (0-indexed 6..16)
    random.seed(42)
    boulder = setter.get_boulder(span=170, version="tb2")
    cfg = commons.board_config("tb2")
    lo, hi = cfg["start_rows"]
    assert (lo, hi) == (6, 17)
    assert len(boulder) >= 2
    for h in boulder[:2]:
        row, col = commons.hold_name_to_pos(h)
        assert lo <= row < hi


def test_get_feet_moonboard_is_noop():
    # moonboard feet are the kickboard: nothing to pick on the wall
    assert setter.get_feet(["A1", "A2"], "2019") == []


def test_get_feet_tb2_start_and_mid(tmp_path, monkeypatch):
    csv_path = tmp_path / "tb2_feet.csv"
    csv_path.write_text(
        "X,Y,hold,type,texture,orientation,can_match\n"
        "4,10,E11,jug,black,N,True\n"      # start hand: row 10 (start zone), col 4
        "8,16,I17,pinch,black,NW,True\n"   # mid hand: row 16, col 8
        "4,2,E3,foot,black,N,False\n"      # foot zone row 2, col 4 (under start hand)
        "6,3,G4,foot,black,N,False\n"      # foot zone row 3, col 6 (within +/-3)
        "2,2,C3,foot,black,N,False\n"      # foot zone row 2, col 2 (within +/-3)
        "8,15,I16,foot,black,N,False\n"    # mid foot: row 15, right under I17 (10 cm)
    )
    monkeypatch.setitem(commons.HOLDS_EVAL_PATH, "tb2", str(csv_path))
    random.seed(0)
    feet = setter.get_feet(["E11", "I17"], "tb2")
    raw = commons.load_holds_raw("tb2")
    # every picked hold is a foot-only hold, no duplicates
    assert all(raw[h]["type"] == "foot" for h in feet)
    assert len(feet) == len(set(feet))
    # I16 is the only mid candidate under I17 -> always picked
    assert "I16" in feet
    # start feet: 1 or 2, in the foot zone (rows 1-6), under the start hand column band
    foot_rows = commons.board_config("tb2")["foot_rows"]
    start_feet = [h for h in feet if commons.hold_name_to_pos(h)[0] < foot_rows]
    assert 1 <= len(start_feet) <= 2
    for h in start_feet:
        row, col = commons.hold_name_to_pos(h)
        assert row < foot_rows
        assert abs(col - 4) <= 3  # start hand E11 is col 4


def test_save_hold_data_roundtrip(tmp_path, monkeypatch):
    csv_path = tmp_path / "tb2_test.csv"
    monkeypatch.setitem(commons.HOLDS_EVAL_PATH, "tb2", str(csv_path))
    commons.save_hold_data("tb2", "AA5", "jug", "black", "SW", True)
    assert commons.load_holds_raw("tb2")["AA5"] == {
        "type": "jug", "texture": "black", "orientation": "SW", "can_match": True,
    }
    # re-saving the same hold updates in place (no duplicate row)
    commons.save_hold_data("tb2", "AA5", "crimp", "white", "N", False)
    with open(csv_path) as f:
        hold_rows = [r for r in csv.reader(f) if r and r[2] == "AA5"]
    assert len(hold_rows) == 1
    assert commons.load_holds_raw("tb2")["AA5"]["type"] == "crimp"
    assert commons.load_holds_raw("tb2")["AA5"]["can_match"] is False