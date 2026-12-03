"""Проверка дрифта, качества классификации и полноты по полу."""

from pathlib import Path

import pandas as pd
from evidently import BinaryClassification, DataDefinition, Dataset, Report
from evidently.metrics import F1Score, ValueDrift

DRIFT_P_VALUE = 0.01
RECALL_GAP_LIMIT = 0.20


def evaluate_batch(reference: pd.DataFrame, batch: pd.DataFrame, report_path: Path) -> dict:

    columns = ["Age", "Status", "prediction"]

    definition = DataDefinition(
        numerical_columns=["Age"],
        categorical_columns=["Status", "prediction"],
        classification=[
            BinaryClassification(target="Status", prediction_labels="prediction", pos_label="D")
        ],
    )
    reference_data = Dataset.from_pandas(reference[columns], data_definition=definition)
    current_data = Dataset.from_pandas(batch[columns], data_definition=definition)

    age_drift = ValueDrift(column="Age", method="ks", threshold=DRIFT_P_VALUE)
    status_drift = ValueDrift(column="Status", method="chisquare", threshold=DRIFT_P_VALUE)

    f1 = F1Score()
    report = Report([age_drift, status_drift, f1])
    snapshot = report.run(current_data=current_data, reference_data=reference_data)

    age_p_value = float(snapshot.metric_results[age_drift.metric_id].value)
    status_p_value = float(snapshot.metric_results[status_drift.metric_id].value)

    result = {
        "rows": len(batch),
        "positive_share": float(batch["Status"].eq("D").mean()),
        "f1": float(snapshot.metric_results[f1.metric_id].value),
        "drift": {
            "Age": {"p_value": age_p_value, "detected": age_p_value <= DRIFT_P_VALUE},
            "Status": {"p_value": status_p_value, "detected": status_p_value < DRIFT_P_VALUE},
        },
        "fairness": compare_group_recall(batch),
    }

    # Заменяем предыдущий отчёт только после полной записи нового.
    temporary_path = report_path.with_suffix(".tmp")
    snapshot.save_html(str(temporary_path))
    temporary_path.replace(report_path)
    return result


def compare_group_recall(batch: pd.DataFrame) -> dict:

    groups = []

    for sex, rows in batch.groupby("Sex", sort=True):

        actual_positive = rows["Status"].eq("D")
        positives = int(actual_positive.sum())
        true_positives = int((actual_positive & rows["prediction"].eq("D")).sum())

        groups.append({
            "sex": sex,
            "rows": len(rows),
            "positives": positives,
            "true_positives": true_positives,
            "recall": true_positives / positives if positives else None,
        })

    recalls = [group["recall"] for group in groups if group["recall"] is not None]
    gap = abs(recalls[0] - recalls[1]) if len(recalls) == 2 else None
    
    return {
        "groups": groups,
        "recall_gap": gap,
        "limit": RECALL_GAP_LIMIT,
        "flagged": gap >= RECALL_GAP_LIMIT if gap is not None else None,
    }
