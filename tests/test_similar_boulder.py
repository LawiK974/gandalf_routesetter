import json

from moonboard import similar_boulder as sb


def test_jaccard_similarity_identical_sets():
    assert sb.jaccard_similarity({"A1", "B2"}, {"B2", "A1"}) == 1.0


def test_jaccard_similarity_partial_overlap():
    assert sb.jaccard_similarity({"A1", "B2", "C3"}, {"B2", "C3", "D4"}) == 0.5


def test_jaccard_similarity_disjoint_sets():
    assert sb.jaccard_similarity({"A1"}, {"B2"}) == 0.0


def test_jaccard_similarity_empty_sets():
    assert sb.jaccard_similarity(set(), set()) == 0.0


def test_similar_boulders_returns_only_best_scoring():
    boulder_list = [
        {"holds": ["A1", "B2"], "name": "exact"},
        {"holds": ["A1", "B2", "C3"], "name": "partial"},
        {"holds": ["D5"], "name": "unrelated"},
    ]
    similar, score = sb.similar_boulders(["A1", "B2"], boulder_list)
    assert score == 1.0
    assert [b["name"] for b in similar] == ["exact"]
    # the score field is stripped from the returned boulders
    assert all("score" not in b for b in similar)


def test_similar_boulders_keeps_ties():
    boulder_list = [
        {"holds": ["A1", "B2"], "name": "tie1"},
        {"holds": ["A1", "B2"], "name": "tie2"},
        {"holds": ["C3"], "name": "other"},
    ]
    similar, score = sb.similar_boulders(["A1", "B2"], boulder_list)
    assert score == 1.0
    assert {b["name"] for b in similar} == {"tie1", "tie2"}


def test_load_boulders_from_dataset_reads_fixture(tmp_path):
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
    boulders = sb.load_boulders_from_dataset(str(dataset_path))
    assert len(boulders) == 1
    # holds are sorted (no uppercasing here, unlike commons.load_boulders_from_dataset)
    assert boulders[0]["holds"] == ["A1", "B2", "C3"]
    assert boulders[0]["name"] == "Mini boulder"
    assert boulders[0]["grade"] == "7A"
    assert boulders[0]["setter"] == "tester"