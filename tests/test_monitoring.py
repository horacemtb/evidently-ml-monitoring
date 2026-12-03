from pathlib import Path

import pandas as pd
import pytest

from monitoring import service
from monitoring.checks import compare_group_recall
from monitoring.model import load_data, prepare_batch, split_data


@pytest.fixture(scope="module")
def monitor(tmp_path_factory):
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(service, "OUTPUTS", tmp_path_factory.mktemp("reports"))
        yield service.Monitor()


def test_splits_do_not_share_rows():
    data_path = Path(__file__).resolve().parents[1] / "data" / "train.csv"
    data = load_data(data_path)
    train, reference, current = split_data(data)

    train_ids = set(train["id"])
    reference_ids = set(reference["id"])
    current_ids = set(current["id"])
    assert train_ids.isdisjoint(reference_ids)
    assert train_ids.isdisjoint(current_ids)
    assert reference_ids.isdisjoint(current_ids)
    assert train_ids | reference_ids | current_ids == set(data["id"])


def test_drift_is_detected_and_f1_falls_below_threshold(monitor):
    normal = monitor.results["normal"]
    drift = monitor.run("drift")

    for column in ("Age", "Status"):
        assert not normal["drift"][column]["detected"]
        assert drift["drift"][column]["detected"]

    threshold = drift["f1_threshold"]
    assert drift["f1"] < threshold < normal["f1"]
    assert service.registry.get_sample_value("model_f1_score") == drift["f1"]
    assert service.registry.get_sample_value("model_f1_threshold") == threshold
    assert (service.OUTPUTS / "drift.html").is_file()


def test_bias_raises_fairness_signal_without_changing_labels(monitor):
    batch = prepare_batch(monitor.model, monitor.current, "bias")
    pd.testing.assert_frame_equal(batch.drop(columns="prediction"), monitor.current)

    normal = monitor.results["normal"]["fairness"]
    bias = compare_group_recall(batch)
    assert normal["flagged"] is False
    assert bias["flagged"] is True

    normal_groups = {group["sex"]: group for group in normal["groups"]}
    bias_groups = {group["sex"]: group for group in bias["groups"]}
    assert bias_groups["F"] == normal_groups["F"]
    assert bias_groups["M"]["recall"] < normal_groups["M"]["recall"]
