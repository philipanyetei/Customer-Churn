# Step 1: Business problem

## Stakeholder
**Head of Customer Retention** (primary decision-maker). Finance uses the revenue exposure figures;
Marketing designs and runs the retention offers.

## Decision to be made
Which customer segments should the retention team prioritise next quarter, and which levers should
the offers use?

| Lever | Example action |
|---|---|
| Contract | Discounted upgrade from month-to-month to a 12-month term |
| Lifecycle | Onboarding journey for customers in their first year |
| Product | Bundle online security / tech support for fiber customers |
| Billing | Incentive to move from electronic check to automatic payment |
| Targeting | Contact the highest-risk customers first using a churn score |

## Why it matters
- About 1 in 4 customers in the dataset has churned (26.5%).
- Churners carry about **$139K of monthly recurring revenue** (≈ $1.67M a year at current prices), which is 30.5%
  of the total. They pay more per month than customers who stay.
- Keeping an existing customer is usually cheaper than acquiring a new one.

## What success means
1. The segments holding most of the churned revenue are identified and quantified.
2. Every recommendation is backed by a chart, a churn rate **and** a customer count.
3. A targeting model ranks customers so that contacting the top 20% reaches materially more than 20% of
   churners. It must clearly beat a "predict nobody churns" baseline on recall.

## Business questions → analysis → chart

| # | Question | Analysis (Step 4) | Chart (Step 5) |
|---|---|---|---|
| Q1 | How big is the churn problem in customers and revenue? | Descriptive | 100% stacked bar: customers vs revenue |
| Q2 | When in the lifecycle does churn happen? | Trend (tenure) | Line: churn rate by tenure month |
| Q3 | Which contract, billing and service terms carry the highest churn? | Group comparison | Small-multiple ranked bars |
| Q4 | Which add-on services are associated with lower churn? | Group comparison | Dumbbell: with vs without add-on |
| Q5 | Do churners pay more per month? | Distribution | Overlaid distributions + price-band bars |
| Q6 | Which segments hold the most churned revenue? | Group comparison (2-way, 3-way) | Heatmap + ranked revenue bars |
| Q7 | Which attributes are most correlated with churn? | Correlation | Diverging bar + correlation matrix |
| Q8 | Can a model rank customers so outreach reaches churners first? | Predictive model | Cumulative gains, ROC, confusion matrix |
