import pytest

from moonboard import beta, commons


@pytest.fixture(scope="module")
def holds_data():
    return commons.load_holds_data("2019")


def test_is_crossing():
    # right hand crosses to the left of the previous left-hand hold
    assert beta.is_crossing("RA2", "LB3") is True
    assert beta.is_crossing("RC3", "LF5") is True
    # same column or same hand: not a crossing
    assert beta.is_crossing("RA2", "LA2") is False
    assert beta.is_crossing("RA2", "RA3") is False
    assert beta.is_crossing("RA2", None) is False


def test_is_match():
    assert beta.is_match("RA2", "LA2") is True
    assert beta.is_match("RA2", "LA3") is False
    assert beta.is_match("RA2", "RA2") is False
    assert beta.is_match("RA2", None) is False


def test_is_bump():
    assert beta.is_bump("RA3", "RA2") is True
    assert beta.is_bump("RA2", "LA2") is False
    assert beta.is_bump("RA2", None) is False


def test_filter_not_already_used_holds():
    boulder = ["A1", "A2", "A3"]
    # A2 used by both hands -> removed; A1 (left only) and A3 (unused) kept
    moves = ["LA1", "RA2", "RA2", "LA2"]
    assert beta.filter_not_already_used_holds(boulder, moves) == ["A1", "A3"]
    # a hold used by only one hand stays available
    moves = ["LA1", "RA2"]
    assert beta.filter_not_already_used_holds(boulder, moves) == ["A1", "A2", "A3"]


def test_find_previous_other_hand_mouv():
    assert beta.find_previous_other_hand_mouv(["LA1", "RA2", "LA3"]) == (1, "RA2")
    assert beta.find_previous_other_hand_mouv(["LA1", "RA2"]) == (0, "LA1")
    assert beta.find_previous_other_hand_mouv(["LA1"]) == (None, None)


def test_evaluate_beta_difficulty(holds_data):
    score = beta.evaluate_beta_difficulty(["LA1", "RA2", "LA3"], holds_data)
    assert score["mouvs"] == 1
    assert score["holds"] == 3
    assert score["matches"] == 0
    assert score["crosses"] == 0
    assert score["bumps"] == 0
    assert score["max_distance"] == commons.INSERT_DISTANCE
    assert score["mean"] == (
        int(holds_data["LA1"]["difficulty"])
        + int(holds_data["RA2"]["difficulty"])
        + int(holds_data["LA3"]["difficulty"])
    )


def test_beta_listing_finds_betas_ending_on_last_hold(holds_data):
    boulder = ["A1", "A2", "A3"]
    betas = beta.beta_listing(boulder, holds_data, span=170, start_holds=["A1", "A2"])
    assert betas
    for b in betas:
        assert b[-1][1:] == "A3"


def test_beta_listing_single_start_hold(holds_data):
    betas = beta.beta_listing(["A1", "A2", "A3"], holds_data, span=170, start_holds=["A1"])
    assert betas
    for b in betas:
        assert b[0] == "LA1"
        assert b[1] == "RA1"


def test_beta_listing_invalid_start_holds(holds_data):
    # more than 2 start holds are not supported
    with pytest.raises(ValueError):
        beta.beta_listing(["A1", "A2", "A3"], holds_data, start_holds=["A1", "A2", "A3"])


def test_filter_only_finishing_beta():
    boulder = ["A1", "A2", "A3"]
    betas = [["LA1", "RA2"], ["LA1", "RA2", "LA3"], ["LA1", "RA3"]]
    finishing = list(beta.filter_only_finishing_beta(betas, boulder))
    # both remaining betas end on the last boulder hold A3
    assert finishing == [["LA1", "RA2", "LA3"], ["LA1", "RA3"]]


def test_best_betas_prefers_most_holds_and_fewest_moves(holds_data):
    boulder = ["A1", "A2", "A3"]
    betas = beta.beta_listing(boulder, holds_data, span=170, start_holds=["A1", "A2"])
    best = beta.best_betas(boulder, betas, holds_data, max_betas=3, start_holds=["A1", "A2"])
    assert best
    assert len(best) <= 3
    max_holds = max(len({m[1:] for m in b}) for b in betas)
    min_moves = min(len(b) for b in best)
    for b in best:
        assert len({m[1:] for m in b}) == max_holds
        assert len(b) == min_moves
        assert b[-1][1:] == "A3"


def test_best_betas_empty_input():
    assert beta.best_betas(["A1"], [], {}, max_betas=3) == []


def test_main_returns_evaluated_betas():
    result = beta.main(
        170,
        boulder_dict={
            "holds": ["A1", "A2", "A3"],
            "start": ["A1", "A2"],
            "end": ["A3"],
            "version": "2019",
        },
    )
    assert result
    for entry in result:
        assert "beta" in entry
        assert entry["beta"][-1][1:] == "A3"


def test_main_accepts_json_string_boulder():
    result = beta.main(170, '["A1", "A2", "A3"]')
    assert result