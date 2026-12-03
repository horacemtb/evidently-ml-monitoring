"""Prepare the data, fit the classifier and simulate monitored batches."""

from pathlib import Path
from typing import Literal

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder

Scenario = Literal["normal", "drift", "bias"]
SEED = 42
AGE_SHIFT_DAYS = round(5 * 365.25)
POSITIVE_FRACTION_KEPT = 0.20
PREDICTION_FRACTION_SUPPRESSED = 0.75

NUMERIC_FEATURES = [
    "Age",
    "Bilirubin",
    "Cholesterol",
    "Albumin",
    "Copper",
    "Alk_Phos",
    "SGOT",
    "Tryglicerides",
    "Platelets",
    "Prothrombin",
    "Stage",
]
CATEGORICAL_FEATURES = ["Drug", "Ascites", "Hepatomegaly", "Spiders", "Edema"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def load_data(path: Path) -> pd.DataFrame:
    data = pd.read_csv(path)
    required_columns = ["id", "Status", "Sex", *FEATURES]
    missing_columns = sorted(set(required_columns) - set(data.columns))
    if missing_columns:
        raise ValueError(f"Missing columns in {path}: {', '.join(missing_columns)}")
    if data[required_columns].isna().any().any():
        raise ValueError(f"Missing values in required columns in {path}")
    if data["id"].duplicated().any():
        raise ValueError(f"Duplicate ids in {path}")
    if not data["Status"].isin(["C", "CL", "D"]).all():
        raise ValueError(f"Expected only C, CL and D in Status in {path}")
    if not data["Sex"].isin(["F", "M"]).all():
        raise ValueError(f"Expected only F and M in Sex in {path}")

    data = data.loc[data["Status"] != "CL", required_columns].copy()
    strata = data.groupby(["Sex", "Status"]).size()
    if len(strata) != 4 or strata.min() < 5:
        raise ValueError("Every Sex and Status combination needs at least five rows")
    return data


def split_data(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    # Keep both outcomes represented in each group in the two held-out splits.
    train, held_out = train_test_split(
        data, test_size=0.40, stratify=data[["Sex", "Status"]], random_state=SEED
    )
    reference, current = train_test_split(
        held_out, test_size=0.50, stratify=held_out[["Sex", "Status"]], random_state=SEED
    )
    return train, reference, current


def fit_model(train: pd.DataFrame) -> Pipeline:
    # Sex is retained for group evaluation. N_Days describes recorded follow-up.
    preprocessor = ColumnTransformer(
        [
            ("numeric", "passthrough", NUMERIC_FEATURES),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )
    forest = RandomForestClassifier(
        n_estimators=160,
        min_samples_leaf=4,
        class_weight="balanced_subsample",
        random_state=SEED,
        n_jobs=2,
    )
    model = make_pipeline(preprocessor, forest)
    model.fit(train[FEATURES], train["Status"])
    return model


def predict_batch(model: Pipeline, data: pd.DataFrame) -> pd.DataFrame:
    batch = data.copy()
    batch["prediction"] = model.predict(batch[FEATURES])
    return batch


def prepare_batch(model: Pipeline, current: pd.DataFrame, scenario: Scenario) -> pd.DataFrame:
    batch = current.copy()
    if scenario == "drift":
        # Change the class mix by removing whole rows while preserving their labels.
        cases = batch.loc[batch["Status"] == "D"]
        removed = cases.sample(frac=1 - POSITIVE_FRACTION_KEPT, random_state=SEED)
        batch = batch.drop(index=removed.index)
        batch["Age"] += AGE_SHIFT_DAYS

    batch = predict_batch(model, batch)
    if scenario == "bias":
        # Suppress some positive predictions in M without looking at actual outcomes.
        candidates = batch.loc[(batch["Sex"] == "M") & (batch["prediction"] == "D")]
        suppressed = candidates.sample(frac=PREDICTION_FRACTION_SUPPRESSED, random_state=SEED)
        batch.loc[suppressed.index, "prediction"] = "C"
    return batch
