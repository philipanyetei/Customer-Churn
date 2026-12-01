"""Leakage-aware churn model training and evaluation."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier


from .data import DATA_DICTIONARY

NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges"]
# Only the original source fields are model inputs: no identifier, no target,
# and no derived helper columns (bands/flags) that would double-count signal.
MODEL_FEATURES = [c for c in DATA_DICTIONARY if c not in {"customerID", "Churn"}]


@dataclass
class ModelResults:
    models: dict[str, Pipeline | DummyClassifier]
    metrics: pd.DataFrame
    y_test: pd.Series
    predictions: dict[str, np.ndarray]
    probabilities: dict[str, np.ndarray]
    test_size: float
    random_state: int


def _preprocessor(categorical_features: list[str]) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), NUMERIC_FEATURES),
            (
                "categorical",
                OneHotEncoder(drop="first", handle_unknown="ignore"),
                categorical_features,
            ),
        ]
    )


def _pipeline(
    classifier: LogisticRegression | DecisionTreeClassifier,
    categorical_features: list[str],
) -> Pipeline:
    return Pipeline(
        steps=[
            ("preprocessor", _preprocessor(categorical_features)),
            ("classifier", classifier),
        ]
    )


def train_and_evaluate(
    data: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> ModelResults:
    """Compare a majority baseline, logistic regression, and shallow/deep trees."""
    if not 0 < test_size < 1:
        raise ValueError("test_size must be greater than 0 and less than 1.")

    feature_columns = MODEL_FEATURES
    x = data[feature_columns].astype({c: str for c in feature_columns if c not in NUMERIC_FEATURES})
    y = data["Churn"].eq("Yes").astype(int)
    categorical_features = [
        column for column in feature_columns if column not in NUMERIC_FEATURES
    ]
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )

    models: dict[str, Pipeline | DummyClassifier] = {
        "Majority baseline": DummyClassifier(strategy="most_frequent"),
        "Logistic regression": _pipeline(
            LogisticRegression(max_iter=2000),
            categorical_features,
        ),
        "Decision tree (depth 2)": _pipeline(
            DecisionTreeClassifier(max_depth=2, random_state=random_state),
            categorical_features,
        ),
        "Decision tree (depth 5)": _pipeline(
            DecisionTreeClassifier(max_depth=5, random_state=random_state),
            categorical_features,
        ),
        "Decision tree (depth 20)": _pipeline(
            DecisionTreeClassifier(max_depth=20, random_state=random_state),
            categorical_features,
        ),
    }

    metric_rows: list[dict[str, float | str]] = []
    predictions: dict[str, np.ndarray] = {}
    probabilities: dict[str, np.ndarray] = {}
    for name, model in models.items():
        model.fit(x_train, y_train)
        train_predictions = model.predict(x_train)
        test_predictions = model.predict(x_test)
        test_probabilities = model.predict_proba(x_test)[:, 1]
        predictions[name] = test_predictions
        probabilities[name] = test_probabilities
        metric_rows.append(
            {
                "Model": name,
                "Train accuracy": accuracy_score(y_train, train_predictions),
                "Test accuracy": accuracy_score(y_test, test_predictions),
                "Precision": precision_score(
                    y_test, test_predictions, zero_division=0
                ),
                "Recall": recall_score(y_test, test_predictions, zero_division=0),
                "F1": f1_score(y_test, test_predictions, zero_division=0),
                "ROC AUC": roc_auc_score(y_test, test_probabilities),
            }
        )

    return ModelResults(
        models=models,
        metrics=pd.DataFrame(metric_rows),
        y_test=y_test,
        predictions=predictions,
        probabilities=probabilities,
        test_size=test_size,
        random_state=random_state,
    )


def logistic_odds_ratios(results: ModelResults, limit: int = 8) -> pd.DataFrame:
    """Return strongest logistic effects; numeric effects are per standard deviation."""
    model = results.models["Logistic regression"]
    if not isinstance(model, Pipeline):
        raise TypeError("The logistic regression model is not a preprocessing pipeline.")

    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]
    feature_names = preprocessor.get_feature_names_out()
    coefficients = classifier.coef_[0]
    categorical_columns = preprocessor.transformers_[1][2]
    encoder = preprocessor.named_transformers_["categorical"]
    reference_categories = {
        column: categories[0]
        for column, categories in zip(categorical_columns, encoder.categories_)
    }
    rows = []

    for feature_name, coefficient in zip(feature_names, coefficients):
        prefix, _, feature = feature_name.partition("__")
        if prefix == "numeric":
            label = f"{feature} (per standard deviation)"
        else:
            matching_column = next(
                (column for column in categorical_columns if feature.startswith(f"{column}_")),
                None,
            )
            if matching_column is None:
                label = feature
            else:
                category = feature[len(matching_column) + 1 :]
                reference = reference_categories[matching_column]
                label = f"{matching_column} = {category} (vs {reference})"
        rows.append(
            {
                "Feature": label,
                "Coefficient": float(coefficient),
                "Odds ratio": float(np.exp(coefficient)),
                "Log odds": float(coefficient),
            }
        )

    return (
        pd.DataFrame(rows)
        .assign(absolute_effect=lambda frame: frame["Coefficient"].abs())
        .sort_values("absolute_effect", ascending=False)
        .head(limit)
        .drop(columns="absolute_effect")
        .reset_index(drop=True)
    )


def cumulative_gains(results: ModelResults, model: str = "Logistic regression") -> pd.DataFrame:
    """Share of all holdout churners captured when contacting the top-scored X% of customers."""
    scored = pd.DataFrame({"actual": results.y_test.to_numpy(), "score": results.probabilities[model]})
    scored = scored.sort_values("score", ascending=False).reset_index(drop=True)
    scored["contacted_share"] = (scored.index + 1) / len(scored)
    scored["churners_captured"] = scored["actual"].cumsum() / scored["actual"].sum()
    points = [0.0] + [round(x / 20, 2) for x in range(1, 21)]
    rows = [{"contacted_share": 0.0, "churners_captured": 0.0}]
    for share in points[1:]:
        cut = scored[scored["contacted_share"] <= share + 1e-9].iloc[-1]
        rows.append({"contacted_share": share, "churners_captured": float(cut["churners_captured"])})
    out = pd.DataFrame(rows)
    out["lift"] = out["churners_captured"] / out["contacted_share"].where(out["contacted_share"] > 0)
    return out
