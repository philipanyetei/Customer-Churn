import sys
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from churn_analysis import analysis as an  # noqa: E402
from churn_analysis import charts  # noqa: E402
from churn_analysis.cleaning import clean_data  # noqa: E402
from churn_analysis.data import load_raw_data  # noqa: E402
from churn_analysis.modeling import MODEL_FEATURES, cumulative_gains, train_and_evaluate  # noqa: E402


class Fixtures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = load_raw_data()
        cls.df, cls.report = clean_data(cls.raw)


class CleaningTests(Fixtures):
    def test_no_rows_dropped_and_total_charges_filled(self):
        self.assertEqual(self.report.raw_rows, 7043)
        self.assertEqual(self.report.clean_rows, 7043)
        self.assertEqual(self.report.missing_by_column["TotalCharges"], 11)
        self.assertFalse(self.df["TotalCharges"].isna().any())
        # The 11 blanks are brand-new customers, so 0 is the correct value.
        self.assertTrue(self.df.loc[self.df["TotalCharges"].eq(0), "tenure"].eq(0).all())

    def test_raw_frame_is_not_mutated(self):
        self.assertFalse(pd.api.types.is_numeric_dtype(self.raw["TotalCharges"]))
        self.assertEqual(set(self.raw["SeniorCitizen"].unique()), {0, 1})

    def test_categories_are_consistent(self):
        self.assertEqual(set(self.df["SeniorCitizen"].unique()), {"Yes", "No"})
        self.assertEqual(list(self.df["Contract"].cat.categories), ["Month-to-month", "One year", "Two year"])
        self.assertEqual(self.df["customerID"].nunique(), len(self.df))


class AnalysisTests(Fixtures):
    def test_headline_kpis(self):
        k = an.headline_kpis(self.df)
        self.assertEqual(k["churned"], 1869)
        self.assertAlmostEqual(k["churn_rate"], 0.2654, places=4)
        self.assertGreater(k["mrr_lost_share"], k["churn_rate"])  # churners pay more

    def test_contract_rates_are_ordered(self):
        rates = an.churn_rate_by(self.df, "Contract").set_index("level")["churn_rate"]
        self.assertGreater(rates["Month-to-month"], rates["One year"])
        self.assertGreater(rates["One year"], rates["Two year"])

    def test_segment_shares_sum_to_at_most_one(self):
        top = an.top_revenue_segments(self.df, limit=100, min_customers=1)
        self.assertAlmostEqual(top["share_of_lost"].sum(), 1.0, places=6)


class ModelTests(Fixtures):
    def test_model_inputs_exclude_id_target_and_derived_columns(self):
        for banned in ["customerID", "Churn", "churn_flag", "tenure_band", "AutoPay"]:
            self.assertNotIn(banned, MODEL_FEATURES)

    def test_logistic_beats_baseline_and_gains_beat_random(self):
        results = train_and_evaluate(self.df)
        m = results.metrics.set_index("Model")
        self.assertEqual(m.loc["Majority baseline", "Recall"], 0)
        self.assertGreater(m.loc["Logistic regression", "Recall"], 0.4)
        gains = cumulative_gains(results)
        at20 = gains.loc[gains["contacted_share"].round(2).eq(0.2), "churners_captured"].iloc[0]
        self.assertGreater(at20, 0.35)


class ChartTests(Fixtures):
    def test_every_chart_builds_with_a_title_and_answer(self):
        results = train_and_evaluate(self.df)
        figures = [
            charts.outcome_mix_chart(self.df), charts.tenure_trend_chart(self.df), charts.drivers_panel(self.df),
            charts.addon_dumbbell_chart(self.df), charts.price_chart(self.df), charts.price_band_chart(self.df),
            charts.segment_heatmap(self.df), charts.top_segments_chart(self.df), charts.correlation_chart(self.df),
            charts.numeric_correlation_heatmap(self.df), charts.gains_chart(results),
            charts.model_metrics_chart(results), charts.roc_chart(results), charts.confusion_chart(results),
            charts.odds_ratio_chart(results), charts.tree_depth_chart(results),
        ]
        for fig in figures:
            self.assertTrue(fig.layout.title.text)
            self.assertTrue(fig.layout.title.subtitle.text)

    def test_charts_survive_a_narrow_filter(self):
        subset = self.df[self.df["Contract"].astype(str).eq("Two year") & self.df["InternetService"].astype(str).eq("DSL")]
        charts.drivers_panel(subset)
        charts.segment_heatmap(subset)
        charts.top_segments_chart(subset)
        charts.addon_dumbbell_chart(self.df[self.df["InternetService"].astype(str).eq("No")])


class DashboardTests(unittest.TestCase):
    def test_app_runs_with_and_without_filters(self):
        from streamlit.testing.v1 import AppTest

        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180).run()
        self.assertFalse(app.exception, [e.value for e in app.exception])
        app.sidebar.multiselect[0].set_value(["Month-to-month"]).run()
        self.assertFalse(app.exception, [e.value for e in app.exception])
        app.selectbox[0].set_value("tenure_band").run()
        self.assertFalse(app.exception, [e.value for e in app.exception])


if __name__ == "__main__":
    unittest.main()
