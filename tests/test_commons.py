import csv
import json

import pytest

from moonboard import commons


def test_sort_boulder_holds_dedups_and_sorts_column_first():
    assert commons.sort_boulder_holds(["B3", "A1", "A1", "A2", "B2"]) == ["A1", "A2", "B2", "B3"]


def test_get_hold_name_and_pos_roundtrip():
    assert commons.get_hold_name((0, 0)) == "A1"
    assert commons.get_hold_name((17, 10)) == "K18"
    assert commons.hold_name_to_pos("A1") == (0, 0)
    assert commons.hold_name_to_pos("K18") == (17, 10)
    for row in range(commons.SIZE[0]):
        for col in range(commons.SIZE[1]):
            assert commons.hold_name_to_pos(commons.get_hold_name((row, col))) == (row, col)


def test_get_distance_is_multiples_of_insert_distance():
    assert commons.get_distance("A1", "A1") == 0.0
    assert commons.get_distance("A1", "A2") == pytest.approx(commons.INSERT_DISTANCE)
    assert commons.get_distance("A1", "B1") == pytest.approx(commons.INSERT_DISTANCE)
    assert commons.get_distance_pos((0, 0), (3, 4)) == pytest.approx(5 * commons.INSERT_DISTANCE)


def test_get_hold_difficulty_is_normalized_between_1_and_15():
    easy = {"can_match": True, "type": "jug", "orientation": "N", "texture": "woodc"}
    hard = {"can_match": False, "type": "pocket", "orientation": "E", "texture": "yellow"}
    for hand in ("L", "R"):
        assert 1 <= commons.get_hold_difficulty(hand, easy) <= 15
        assert 1 <= commons.get_hold_difficulty(hand, hard) <= 15
    assert commons.get_hold_difficulty("L", hard) > commons.get_hold_difficulty("L", easy)


def test_get_hold_difficulty_depends_on_hand():
    hold_data = {"can_match": False, "type": "jug", "orientation": "E", "texture": "woodc"}
    assert commons.get_hold_difficulty("L", hold_data) != commons.get_hold_difficulty("R", hold_data)


def test_load_holds_data_reads_csv_with_hand_variants():
    holds_data = commons.load_holds_data("2019")
    with open(commons.HOLDS_EVAL_PATH["2019"]) as f:
        nb_rows = sum(1 for _ in csv.DictReader(f))
    # 1 row per hold, 3 entries per hold: base name + L/R variants
    assert len(holds_data) == 3 * nb_rows
    assert holds_data["A1"]["can_match"] is False
    assert holds_data["A2"]["can_match"] is True
    assert isinstance(holds_data["LA1"]["difficulty"], float)
    assert isinstance(holds_data["RA1"]["difficulty"], float)


def test_load_holds_data_excludes_foot_holds(tmp_path, monkeypatch):
    csv_path = tmp_path / "foot_test.csv"
    csv_path.write_text(
        "X,Y,hold,type,texture,orientation,can_match\n"
        "6,0,A7,jug,black,N,True\n"
        "34,0,A35,foot,black,N,True\n"
    )
    monkeypatch.setitem(commons.HOLDS_EVAL_PATH, "tb2", str(csv_path))
    holds_data = commons.load_holds_data("tb2")
    assert "A7" in holds_data
    assert "A35" not in holds_data


def test_load_boulders_from_dataset_parses_structure(tmp_path):
    dataset = {
        "data": [
            {
                "name": "Mini boulder",
                "setby": "tester",
                "grade": "7A",
                "userGrade": None,
                "userRating": 5,
                "repeats": 30,
                "isBenchmark": True,
                "method": "Feet follow hands",
                "moves": [
                    {"description": "A1", "isStart": True, "isEnd": False},
                    {"description": "B2", "isStart": False, "isEnd": False},
                    {"description": "C3", "isStart": False, "isEnd": True},
                ],
            }
        ]
    }
    dataset_path = tmp_path / "mini.json"
    dataset_path.write_text(json.dumps(dataset))
    boulders = commons.load_boulders_from_dataset({"2019": str(dataset_path)}, version="2019")
    assert len(boulders) == 1
    boulder = boulders[0]
    # holds are sorted and uppercased by commons.sort_boulder_holds
    assert boulder["holds"] == ["A1", "B2", "C3"]
    assert boulder["start"] == ["A1"]
    assert boulder["end"] == ["C3"]
    assert boulder["name"] == "Mini boulder"
    assert boulder["grade"] == "7A"
    assert boulder["version"] == "2019"


def test_in_start_zone_matches_board_config():
    # moonboard (default version): start zone = rows 1-6
    assert commons.in_start_zone("A1")
    assert commons.in_start_zone("K6")
    assert not commons.in_start_zone("A7")
    # tb2: start zone = rows 7-17 (foot zone below, above is out)
    assert commons.in_start_zone("A7", "tb2")
    assert commons.in_start_zone("AA17", "tb2")
    assert not commons.in_start_zone("A6", "tb2")
    assert not commons.in_start_zone("A18", "tb2")