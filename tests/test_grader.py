import json
import os
from collections import Counter

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from torch import nn  # noqa: E402

from moonboard import commons, grader  # noqa: E402

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_2019 = os.path.join(
    REPO_ROOT, "2019-boulder_classifier-lr_0.001-epochs_76-hs_512-mae_0.244-acc_84.04.pth"
)


@pytest.fixture(scope="module")
def holds_data():
    return commons.load_holds_data("2019")


@pytest.fixture()
def boulder_dict():
    return {"holds": ["A1", "A2", "A3"], "start": ["A1", "A2"], "end": ["A3"], "version": "2019"}


def test_has_too_much_holds_together():
    assert grader.has_too_much_holds_together([]) is False
    assert grader.has_too_much_holds_together(["A1", "A2"]) is False
    assert grader.has_too_much_holds_together(["A1", "A2", "A3"]) is True
    assert grader.has_too_much_holds_together(["A1", "K18"]) is False


def test_oversample_dataset_by_grade_balances_grades():
    dataset = [
        {"userGrade": "7A", "grade": "7A"},
        {"userGrade": "7A", "grade": "7A"},
        {"userGrade": "7A", "grade": "7A"},
        {"userGrade": "6A+", "grade": "6A+"},
    ]
    oversampled = grader.oversample_dataset_by_grade(dataset)
    counts = Counter(b["userGrade"] for b in oversampled)
    assert counts == {"7A": 3, "6A+": 3}
    assert len(oversampled) == 6


def test_filter_dataset(tmp_path, monkeypatch):
    monkeypatch.setitem(commons.FILTERED_DATASET_PATH, "2019", str(tmp_path / "filtered.json"))
    dataset = [
        {"isBenchmark": True, "setter": "bench", "method": "Feet follow hands", "holds": ["A1", "B5"], "userGrade": "7A", "grade": "7A", "rating": 5, "repeats": 30},
        {"isBenchmark": False, "setter": "s2", "method": "Heel hook", "holds": ["A1", "B5"], "userGrade": "7A", "grade": "7A", "rating": 5, "repeats": 30},
        {"isBenchmark": True, "setter": "bench", "method": "Feet follow hands", "holds": ["A1", "B5"], "userGrade": "8B+", "grade": "8B+", "rating": 5, "repeats": 30},
        {"isBenchmark": False, "setter": "s3", "method": "Feet follow hands", "holds": ["A1"], "userGrade": "7A", "grade": "7A", "rating": 5, "repeats": 30},
        {"isBenchmark": False, "setter": "s4", "method": "Feet follow hands", "holds": ["A1", "B5"], "userGrade": "7A", "grade": "7A", "rating": 5, "repeats": 30},
    ]
    filtered = grader.filter_dataset(dataset, "2019")
    # benchmarks kept; heel-hook method excluded; <3 holds excluded; easy grade 8B+ excluded
    assert [b["setter"] for b in filtered] == ["bench", "s4"]
    # the filtered dataset is written to disk
    assert json.loads((tmp_path / "filtered.json").read_text()) == filtered


def test_vectorize_boulder_features(holds_data):
    boulder = {"holds": ["A1", "A2"], "start": ["A1"], "end": ["A2"], "version": "2019"}
    vector = grader.BoulderDataset.vectorize_boulder(boulder, 11, {"2019": holds_data})
    assert vector.shape == (14, 11)
    # A1: pos (0,0), is_start, crimp, black, SW, cannot match
    assert vector[0, :8].tolist() == [0, 0, 1, 0, 5, 3, 6, 2]
    assert vector[0, 8] == round(commons.get_hold_difficulty("L", holds_data["A1"]))
    assert vector[0, 9] == round(commons.get_hold_difficulty("R", holds_data["A1"]))
    assert vector[0, 10] == 0  # first hold has no previous hold distance
    # A2: pos (1,0), is_end, jug, white, SW, can match, one insert away from A1
    assert vector[1, :8].tolist() == [1, 0, 0, 1, 1, 2, 6, 1]
    assert vector[1, 10] == 1
    # unused rows stay zero
    assert vector[2:].sum() == 0


def test_vectorize_boulder_with_version_feature(holds_data):
    boulder = {"holds": ["A1"], "start": ["A1"], "end": ["A1"], "version": "2019"}
    vector = grader.BoulderDataset.vectorize_boulder(boulder, 12, {"2019": holds_data})
    assert vector.shape == (14, 12)
    assert vector[0, 11] == grader.MOONBOARD_VERSION_DICT["2019"]


def test_boulder_dataset_labels_and_shapes(holds_data):
    boulders = [
        {"holds": ["A1", "A2"], "start": ["A1"], "end": ["A2"], "version": "2019", "userGrade": None, "grade": "7A"},
        {"holds": ["A1", "A2"], "start": ["A1"], "end": ["A2"], "version": "2019", "userGrade": "6A+", "grade": "6A+"},
    ]
    dataset = grader.BoulderDataset(boulders, {"2019": holds_data}, input_size=11)
    assert len(dataset) == 2
    data, label = dataset[0]
    assert data.shape == (14, 11)
    assert label.shape == (12,)
    # userGrade falls back to grade
    assert label.tolist() == grader.GRADE_DICT["7A"][1:]
    _, label2 = dataset[1]
    assert label2.tolist() == grader.GRADE_DICT["6A+"][1:]


def test_prediction2labelindex():
    # label = number of consecutive thresholds passed, starting from the first
    assert grader.prediction2labelindex(torch.tensor([[0.9, 0.1, 0.1]])).tolist() == [1]
    assert grader.prediction2labelindex(torch.tensor([[0.9, 0.9, 0.1]])).tolist() == [2]
    assert grader.prediction2labelindex(torch.tensor([[0.9, 0.9, 0.9]])).tolist() == [3]
    # a prediction failing the first threshold collapses to 0
    assert grader.prediction2labelindex(torch.tensor([[0.1, 0.9, 0.9]])).tolist() == [0]
    batch = torch.tensor([[0.9, 0.9, 0.1], [0.9, 0.1, 0.1]])
    assert grader.prediction2labelindex(batch).tolist() == [2, 1]


def test_prediction2probadist_all_zero_thresholds():
    dist = grader.prediction2probadist(np.zeros(12))
    assert dist["6A+"] == pytest.approx(1.0)
    assert sum(dist.values()) == pytest.approx(1.0)


def test_prediction2probadist_all_one_thresholds():
    dist = grader.prediction2probadist(np.ones(12))
    assert dist["8A+"] == pytest.approx(1.0)
    assert sum(dist.values()) == pytest.approx(1.0)


def test_prediction2probadist_two_adjacent_grades():
    probs = np.array([0.5] + [0.0] * 11)
    dist = grader.prediction2probadist(probs)
    assert dist["6A+"] == pytest.approx(0.5)
    assert dist["6B"] == pytest.approx(0.5)
    assert sum(dist.values()) == pytest.approx(1.0)


def test_focal_loss_with_gamma_zero_equals_bce():
    logits = torch.tensor([[0.5, -0.3], [-0.8, 1.2]])
    target = torch.tensor([[1.0, 0.0], [1.0, 1.0]])
    focal = grader.FocalLoss(gamma=0.0)
    assert focal(logits, target).item() == pytest.approx(nn.BCEWithLogitsLoss()(logits, target).item())


def test_focal_loss_downweights_confident_predictions():
    logits = torch.tensor([[5.0, -5.0]])
    target = torch.tensor([[1.0, 0.0]])
    focal = grader.FocalLoss(gamma=2.0)
    assert focal(logits, target).item() < nn.BCEWithLogitsLoss()(logits, target).item()


def test_focal_loss_sum_reduction():
    logits = torch.tensor([[0.5, -0.3], [-0.8, 1.2]])
    target = torch.tensor([[1.0, 0.0], [1.0, 1.0]])
    focal_sum = grader.FocalLoss(gamma=1.0, reduction="sum")
    focal_mean = grader.FocalLoss(gamma=1.0, reduction="mean")
    assert focal_sum(logits, target).item() == pytest.approx(
        focal_mean(logits, target).item() * logits.numel()
    )


def test_boulder_classifier_output_shape():
    model = grader.BoulderClassifier(input_size=11, hidden_size=32, num_classes=len(grader.GRADE_DICT))
    model.eval()
    with torch.no_grad():
        out = model(torch.randn(2, 14, 11))
    assert out.shape == (2, len(grader.GRADE_DICT) - 1)


@pytest.mark.skipif(not os.path.exists(MODEL_2019), reason="trained model not available")
def test_predict_boulder_grade_returns_grade_distribution(boulder_dict):
    probs = grader.predict_boulder_grade(boulder_dict, MODEL_2019, input_size=11, version="2019")
    assert set(probs) == set(grader.GRADE_DICT)
    assert sum(probs.values()) == pytest.approx(1.0, rel=1e-6)
    assert all(0.0 <= p <= 1.0 for p in probs.values())