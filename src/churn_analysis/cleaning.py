"""Step 3 - Clean the data, recording every check and the action taken."""

from dataclasses import dataclass, field

import pandas as pd

YES_NO = {"Yes", "No"}
EXPECTED_CATEGORIES = {
    "gender": {"Female", "Male"},
    "SeniorCitizen": {0, 1},
    "Partner": YES_NO,
    "Dependents": YES_NO,
    "PhoneService": YES_NO,
    "MultipleLines": {"Yes", "No", "No phone service"},
    "InternetService": {"DSL", "Fiber optic", "No"},
    "OnlineSecurity": {"Yes", "No", "No internet service"},
    "OnlineBackup": {"Yes", "No", "No internet service"},
    "DeviceProtection": {"Yes", "No", "No internet service"},
    "TechSupport": {"Yes", "No", "No internet service"},
    "StreamingTV": {"Yes", "No", "No internet service"},
    "StreamingMovies": {"Yes", "No", "No internet service"},
    "Contract": {"Month-to-month", "One year", "Two year"},
    "PaperlessBilling": YES_NO,
    "PaymentMethod": {
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    },
    "Churn": YES_NO,
}
NUMERIC_COLUMNS = ["tenure", "MonthlyCharges", "TotalCharges"]
ORDERED_CATEGORIES = {
    "Contract": ["Month-to-month", "One year", "Two year"],
    "InternetService": ["No", "DSL", "Fiber optic"],
}
TENURE_BANDS = ([-1, 6, 12, 24, 36, 48, 60, 72], ["0-6", "7-12", "13-24", "25-36", "37-48", "49-60", "61-72"])
PRICE_BANDS = ([0, 35, 70, 90, 200], ["< $35", "$35-70", "$70-90", "$90+"])


@dataclass
class CleaningReport:
    raw_rows: int
    clean_rows: int
    checks: list[dict[str, object]] = field(default_factory=list)
    missing_by_column: dict[str, int] = field(default_factory=dict)
    outliers_by_column: dict[str, int] = field(default_factory=dict)

    def add(self, step: str, check: str, found: int, action: str) -> None:
        self.checks.append({"Step": step, "Check": check, "Issues found": found, "Action taken": action})

    def table(self) -> pd.DataFrame:
        return pd.DataFrame(self.checks)


def _iqr_outliers(series: pd.Series) -> int:
    q1, q3 = series.quantile([0.25, 0.75])
    spread = q3 - q1
    return int(((series < q1 - 1.5 * spread) | (series > q3 + 1.5 * spread)).sum())


def clean_data(raw: pd.DataFrame) -> tuple[pd.DataFrame, CleaningReport]:
    """Return an analysis-ready copy of the raw data and an audit of each check.

    The raw frame is never modified in place.
    """
    df = raw.copy()
    report = CleaningReport(raw_rows=len(raw), clean_rows=0)

    # 1. Incorrect types / whitespace -------------------------------------
    text_columns = df.select_dtypes(include=["object", "string"]).columns
    padded = int(sum((df[c].astype(str) != df[c].astype(str).str.strip()).sum() for c in text_columns))
    df[text_columns] = df[text_columns].apply(lambda s: s.str.strip())
    blank_total = int(df["TotalCharges"].eq("").sum())
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].replace("", pd.NA), errors="coerce")
    report.add("Types", "Leading/trailing whitespace in text fields", padded, "Stripped")
    report.add(
        "Types",
        "TotalCharges stored as text",
        blank_total,
        "Converted to numeric; blank strings became missing values",
    )

    # 2. Missing values ----------------------------------------------------
    report.missing_by_column = {c: int(n) for c, n in df.isna().sum().items()}
    missing_total = df["TotalCharges"].isna()
    all_new_customers = bool(df.loc[missing_total, "tenure"].eq(0).all())
    df["TotalCharges"] = df["TotalCharges"].fillna(0.0)
    report.add(
        "Missing values",
        "Missing TotalCharges",
        int(missing_total.sum()),
        (
            "Filled with 0: every affected customer has tenure 0 (not billed yet)"
            if all_new_customers
            else "Filled with 0 (check: some affected customers have tenure > 0)"
        ),
    )
    report.add("Missing values", "Missing values in any other column", int(df.drop(columns="TotalCharges").isna().sum().sum()), "None required")

    # 3. Duplicates ----------------------------------------------------------
    dup_ids = int(df["customerID"].duplicated().sum())
    dup_rows = int(df.duplicated().sum())
    df = df.drop_duplicates()
    report.add("Duplicates", "Exact duplicate rows", dup_rows, "Removed" if dup_rows else "None found")
    report.add("Duplicates", "Repeated customerID", dup_ids, "Investigate" if dup_ids else "None found")

    # 4. Invalid values -------------------------------------------------------
    invalid = {
        "tenure outside 0-72 months": ~df["tenure"].between(0, 72),
        "MonthlyCharges <= 0": df["MonthlyCharges"] <= 0,
        "TotalCharges < 0": df["TotalCharges"] < 0,
        # Allow 10% slack for price changes over a customer's life.
        "TotalCharges above tenure x MonthlyCharges + 10%": df["TotalCharges"]
        > df["tenure"].clip(lower=1) * df["MonthlyCharges"] * 1.1 + 1,
    }
    for name, mask in invalid.items():
        report.add("Invalid values", name, int(mask.sum()), "Flagged for review, kept" if mask.any() else "None found")

    # 5. Inconsistent categories -------------------------------------------
    unexpected = sum(int((~df[c].isin(v)).sum()) for c, v in EXPECTED_CATEGORIES.items())
    report.add("Categories", "Values outside the documented category sets", unexpected, "None found" if not unexpected else "Investigate")
    df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})
    report.add(
        "Categories",
        "Columns coding a Yes/No flag as 0/1 (SeniorCitizen)",
        1,
        "Recoded to No/Yes for consistency",
    )
    report.add(
        "Categories",
        "'No internet service' / 'No phone service' levels",
        int(df["InternetService"].eq("No").sum()),
        "Kept as a distinct level (meaningful); add-on analysis filters to internet customers",
    )

    # 6. Outliers (screening only) ------------------------------------------
    report.outliers_by_column = {c: _iqr_outliers(df[c]) for c in NUMERIC_COLUMNS}
    report.add(
        "Outliers",
        "1.5 x IQR rule on tenure, MonthlyCharges, TotalCharges",
        sum(report.outliers_by_column.values()),
        "None removed: values are plausible business amounts",
    )

    # Analysis-ready types and derived fields -------------------------------
    for column, order in ORDERED_CATEGORIES.items():
        df[column] = pd.Categorical(df[column], categories=order, ordered=True)
    df["churn_flag"] = df["Churn"].eq("Yes").astype(int)
    df["tenure_band"] = pd.cut(df["tenure"], bins=TENURE_BANDS[0], labels=TENURE_BANDS[1])
    df["price_band"] = pd.cut(df["MonthlyCharges"], bins=PRICE_BANDS[0], labels=PRICE_BANDS[1])
    addons = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]
    df["AddOnCount"] = df[addons].eq("Yes").sum(axis=1)
    df["AutoPay"] = df["PaymentMethod"].str.contains("automatic").map({True: "Yes", False: "No"})

    report.clean_rows = len(df)
    return df.reset_index(drop=True), report
