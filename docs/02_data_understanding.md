# Step 2: Dataset

| Item | Value |
|---|---|
| Source | IBM sample *Telco Customer Churn* dataset, via [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) |
| File | `data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv` (never modified) |
| Rows | 7,043 |
| Columns | 21 (1 identifier, 19 attributes, 1 target) |
| Time period | Undated snapshot. `tenure` (0–72 months) is the only time-like field |
| Unit of observation | One customer account |
| Target | `Churn`: Yes / No (left within the last month) |

## Data dictionary

| Column | Group | Description |
|---|---|---|
| customerID | Identifier | Unique customer ID |
| gender | Demographic | Female / Male |
| SeniorCitizen | Demographic | 65 or older (source 0/1; cleaned to No/Yes) |
| Partner | Demographic | Has a partner |
| Dependents | Demographic | Has dependents |
| tenure | Account | Months with the company |
| PhoneService | Service | Has phone service |
| MultipleLines | Service | Yes / No / No phone service |
| InternetService | Service | DSL / Fiber optic / No |
| OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport, StreamingTV, StreamingMovies | Add-on | Yes / No / No internet service |
| Contract | Account | Month-to-month / One year / Two year |
| PaperlessBilling | Account | Yes / No |
| PaymentMethod | Account | Electronic check / Mailed check / Bank transfer (automatic) / Credit card (automatic) |
| MonthlyCharges | Billing | Current monthly charge (USD) |
| TotalCharges | Billing | Cumulative charges (USD; text in the source) |
| Churn | Target | Yes / No |

Derived during cleaning (used for analysis only, **not** as model inputs): `churn_flag`, `tenure_band`,
`price_band`, `AddOnCount`, `AutoPay`.

## Known limitations
- Fictional IBM sample data; it may not represent a real provider.
- No dates, so there is no calendar trend and no out-of-time model validation.
- Survivorship: long-tenure customers are, by definition, those who did not leave earlier.
- No cancellation reasons, usage, complaints or support history.
- No offer costs or customer lifetime value, so savings from interventions cannot be estimated.
- Observational data: every finding is an association, not a causal effect.
