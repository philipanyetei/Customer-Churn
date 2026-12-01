"""Step 2 - Obtain and understand the dataset."""

from pathlib import Path

import pandas as pd

from .config import RAW_DATA_PATH

DATASET_SOURCE = (
    "IBM sample Telco Customer Churn dataset, distributed via Kaggle "
    "(https://www.kaggle.com/datasets/blastchar/telco-customer-churn)."
)
UNIT_OF_OBSERVATION = "One row per customer account (a single snapshot)."
TIME_PERIOD = (
    "Not dated. The file is a cross-sectional snapshot; 'tenure' (0-72 months) "
    "is the only time-like field, so lifecycle trends use tenure, not calendar time."
)
KNOWN_LIMITATIONS = [
    "Fictional IBM sample data: it may not represent any real provider's customer base.",
    "No dates: churn cannot be trended by calendar month, and models cannot be tested on a future period.",
    "Survivorship: long-tenure customers are, by definition, those who did not churn earlier.",
    "No cancellation reasons, complaints, usage or support-ticket history.",
    "No retention-offer costs or customer lifetime value, so savings cannot be estimated directly.",
    "Observational data: associations are not causal effects.",
]

DATA_DICTIONARY = {
    "customerID": ("Identifier", "Unique customer identifier."),
    "gender": ("Demographic", "Customer gender (Female / Male)."),
    "SeniorCitizen": ("Demographic", "Whether the customer is 65 or older (source coded 0/1; cleaned to No/Yes)."),
    "Partner": ("Demographic", "Whether the customer has a partner."),
    "Dependents": ("Demographic", "Whether the customer has dependents."),
    "tenure": ("Account", "Months the customer has been with the company (0-72)."),
    "PhoneService": ("Service", "Has phone service."),
    "MultipleLines": ("Service", "Has multiple lines (or 'No phone service')."),
    "InternetService": ("Service", "Internet type: DSL, Fiber optic, or No."),
    "OnlineSecurity": ("Add-on", "Online security add-on (or 'No internet service')."),
    "OnlineBackup": ("Add-on", "Online backup add-on."),
    "DeviceProtection": ("Add-on", "Device protection add-on."),
    "TechSupport": ("Add-on", "Premium tech support add-on."),
    "StreamingTV": ("Add-on", "Streaming TV add-on."),
    "StreamingMovies": ("Add-on", "Streaming movies add-on."),
    "Contract": ("Account", "Contract term: Month-to-month, One year, Two year."),
    "PaperlessBilling": ("Account", "Uses paperless billing."),
    "PaymentMethod": ("Account", "Electronic check, Mailed check, Bank transfer (automatic), Credit card (automatic)."),
    "MonthlyCharges": ("Billing", "Current monthly charge in USD."),
    "TotalCharges": ("Billing", "Cumulative charges in USD (stored as text in the source)."),
    "Churn": ("Target", "Whether the customer left within the last month (Yes / No)."),
}


def load_raw_data(path: str | Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Read the source CSV exactly as supplied (all values kept as read)."""
    raw = pd.read_csv(path)
    missing = set(DATA_DICTIONARY).difference(raw.columns)
    if missing:
        raise ValueError("Dataset is missing expected columns: " + ", ".join(sorted(missing)))
    return raw


def dataset_overview(raw: pd.DataFrame) -> dict[str, object]:
    """Headline facts for the dataset card."""
    return {
        "Source": DATASET_SOURCE,
        "Rows": len(raw),
        "Columns": raw.shape[1],
        "Time period": TIME_PERIOD,
        "Unit of observation": UNIT_OF_OBSERVATION,
    }


def data_dictionary_table(raw: pd.DataFrame) -> pd.DataFrame:
    """Data dictionary enriched with the source dtype and an example value."""
    rows = []
    for column in raw.columns:
        group, meaning = DATA_DICTIONARY.get(column, ("Other", ""))
        series = raw[column]
        rows.append(
            {
                "Column": column,
                "Group": group,
                "Description": meaning,
                "Source dtype": str(series.dtype),
                "Distinct values": int(series.nunique()),
                "Example": str(series.iloc[0]),
            }
        )
    return pd.DataFrame(rows)
