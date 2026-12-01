"""Step 4 - Explore the data.

Every function takes the cleaned frame and returns a tidy table, so the same
numbers feed the notebook, the generated report, and the dashboard.
"""

import pandas as pd

ADDONS = ["OnlineSecurity", "TechSupport", "OnlineBackup", "DeviceProtection", "StreamingTV", "StreamingMovies"]
DRIVER_COLUMNS = ["Contract", "PaymentMethod", "InternetService", "PaperlessBilling"]


# --- Descriptive analysis -------------------------------------------------

def headline_kpis(df: pd.DataFrame) -> dict[str, float]:
    """Q1: size of the churn problem."""
    churned = df["churn_flag"].eq(1)
    mrr_total = df["MonthlyCharges"].sum()
    mrr_lost = df.loc[churned, "MonthlyCharges"].sum()
    return {
        "customers": len(df),
        "churned": int(churned.sum()),
        "churn_rate": churned.mean() if len(df) else 0.0,
        "mrr_total": mrr_total,
        "mrr_lost": mrr_lost,
        "mrr_lost_share": mrr_lost / mrr_total if mrr_total else 0.0,
        "annualised_lost": mrr_lost * 12,
        "median_tenure": df["tenure"].median(),
        "avg_charge_churned": df.loc[churned, "MonthlyCharges"].mean(),
        "avg_charge_retained": df.loc[~churned, "MonthlyCharges"].mean(),
    }


def descriptive_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Summary statistics of numeric fields split by outcome."""
    stats = (
        df.assign(Outcome=df["Churn"].map({"No": "Retained", "Yes": "Churned"}))
        .groupby("Outcome")[["tenure", "MonthlyCharges", "TotalCharges"]]
        .describe()
        .T.unstack(level=0)
    )
    stats.index.name = "Statistic"
    return stats


def outcome_mix(df: pd.DataFrame) -> pd.DataFrame:
    """Share of customers and of monthly revenue by outcome (part-to-whole)."""
    mix = df.groupby("Churn").agg(Customers=("customerID", "size"), Revenue=("MonthlyCharges", "sum"))
    shares = mix / mix.sum()
    return shares.rename(index={"Yes": "Churned", "No": "Retained"}).reindex(["Retained", "Churned"])


# --- Group comparisons -------------------------------------------------------

def churn_rate_by(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """Churn rate, volume and lost revenue for every level of one column."""
    overall = df["churn_flag"].mean()
    out = (
        df.assign(lost=df["MonthlyCharges"] * df["churn_flag"])
        .groupby(column, observed=True)
        .agg(
            customers=("churn_flag", "size"),
            churned=("churn_flag", "sum"),
            churn_rate=("churn_flag", "mean"),
            mrr_lost=("lost", "sum"),
        )
        .reset_index()
        .rename(columns={column: "level"})
    )
    out["lift"] = out["churn_rate"] / overall if overall else 0.0
    out.insert(0, "dimension", column)
    return out


def addon_impact(df: pd.DataFrame) -> pd.DataFrame:
    """Q4: churn with vs without each add-on, among internet customers only."""
    internet = df[df["InternetService"].astype(str) != "No"]
    rows = []
    for addon in ADDONS:
        has = internet[addon].eq("Yes")
        rows.append(
            {
                "addon": addon,
                "rate_with": internet.loc[has, "churn_flag"].mean(),
                "rate_without": internet.loc[~has, "churn_flag"].mean(),
                "n_with": int(has.sum()),
                "n_without": int((~has).sum()),
            }
        )
    out = pd.DataFrame(rows)
    out["gap_pts"] = (out["rate_without"] - out["rate_with"]) * 100
    return out.sort_values("gap_pts", ascending=False).reset_index(drop=True)


def segment_matrix(df: pd.DataFrame, rows: str = "Contract", cols: str = "InternetService") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Q6: churn rate and customer count for a two-way segmentation."""
    rate = df.pivot_table(index=rows, columns=cols, values="churn_flag", aggfunc="mean", observed=True)
    count = df.pivot_table(index=rows, columns=cols, values="churn_flag", aggfunc="size", observed=True)
    return rate, count


def top_revenue_segments(
    df: pd.DataFrame,
    dimensions: tuple[str, ...] = ("Contract", "InternetService", "PaymentMethod"),
    min_customers: int = 50,
    limit: int = 10,
) -> pd.DataFrame:
    """Q6: segments ranked by churned monthly revenue (where to act first)."""
    out = (
        df.assign(lost=df["MonthlyCharges"] * df["churn_flag"])
        .groupby(list(dimensions), observed=True)
        .agg(customers=("churn_flag", "size"), churn_rate=("churn_flag", "mean"), mrr_lost=("lost", "sum"))
        .reset_index()
    )
    out = out[out["customers"] >= min_customers]
    total_lost = (df["MonthlyCharges"] * df["churn_flag"]).sum()
    out["share_of_lost"] = out["mrr_lost"] / total_lost if total_lost else 0.0
    out["segment"] = out[list(dimensions)].astype(str).agg(" · ".join, axis=1)
    return out.sort_values("mrr_lost", ascending=False).head(limit).reset_index(drop=True)


# --- Trend analysis (lifecycle) ----------------------------------------------

def tenure_trend(df: pd.DataFrame) -> pd.DataFrame:
    """Q2: churn rate across the customer lifecycle (tenure bands)."""
    return churn_rate_by(df, "tenure_band").rename(columns={"level": "tenure_band"})


def tenure_curve(df: pd.DataFrame, window: int = 3) -> pd.DataFrame:
    """Churn rate per tenure month, with a rolling customer-weighted average."""
    by_month = df.groupby("tenure").agg(customers=("churn_flag", "size"), churned=("churn_flag", "sum"))
    by_month = by_month.reindex(range(int(df["tenure"].max()) + 1), fill_value=0)
    rolled = by_month.rolling(window, center=True, min_periods=1).sum()
    by_month["churn_rate"] = by_month["churned"] / by_month["customers"].where(by_month["customers"] > 0)
    by_month["smoothed_rate"] = rolled["churned"] / rolled["customers"].where(rolled["customers"] > 0)
    return by_month.reset_index()


# --- Distribution analysis -------------------------------------------------------

def price_band_rates(df: pd.DataFrame) -> pd.DataFrame:
    """Q5: churn rate by monthly-charge band."""
    return churn_rate_by(df, "price_band").rename(columns={"level": "price_band"})


# --- Correlation analysis -----------------------------------------------------

def churn_correlations(df: pd.DataFrame, limit: int = 14) -> pd.DataFrame:
    """Q7: Pearson (point-biserial) correlation of each encoded attribute with churn."""
    features = [
        c for c in df.columns
        if c not in {"customerID", "Churn", "churn_flag", "tenure_band", "price_band", "TotalCharges"}
    ]
    categorical = [c for c in features if not pd.api.types.is_numeric_dtype(df[c])]
    encoded = pd.get_dummies(df[features].astype({c: str for c in categorical}), prefix_sep=" = ", dtype=float)
    # Keep one side of each flag; "No internet/phone service" duplicates InternetService = No.
    redundant = (" = No", " = No internet service", " = No phone service")
    encoded = encoded[[c for c in encoded.columns if c == "InternetService = No" or not c.endswith(redundant)]]
    corr = encoded.corrwith(df["churn_flag"]).dropna()
    out = corr.rename("correlation").rename_axis("feature").reset_index()
    out = out.reindex(out["correlation"].abs().sort_values(ascending=False).index).head(limit)
    return out.reset_index(drop=True)


def numeric_correlation_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Correlation between numeric fields and the churn flag."""
    cols = ["tenure", "MonthlyCharges", "TotalCharges", "AddOnCount", "churn_flag"]
    return df[cols].corr().rename(index={"churn_flag": "Churn"}, columns={"churn_flag": "Churn"})
