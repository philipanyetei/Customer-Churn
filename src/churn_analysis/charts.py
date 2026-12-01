"""Step 5 - Visualise the findings.

One function per business question. Each figure's title is the question and
its subtitle is the data-driven answer, so every chart can stand alone in a
slide, report or dashboard. All figures share one Plotly template.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
from plotly.subplots import make_subplots
from sklearn.metrics import confusion_matrix, roc_curve

from . import analysis as an
from .config import COLORS, DIVERGING, FONT_FAMILY, SEQUENTIAL_BLUE

C = COLORS
OUTCOME_COLORS = {"Retained": C["retained"], "Churned": C["churned"]}

# --------------------------------------------------------------------------
# Theme
# --------------------------------------------------------------------------
_axis = dict(
    showgrid=False,
    zeroline=False,
    showline=True,
    linecolor=C["axis"],
    linewidth=1,
    ticks="outside",
    tickcolor=C["axis"],
    ticklen=4,
    tickfont=dict(color=C["tick"], size=12),
    title=dict(font=dict(color=C["tick"], size=12), standoff=10),
)
pio.templates["churn"] = go.layout.Template(
    layout=dict(
        font=dict(family=FONT_FAMILY, size=13, color=C["ink"]),
        paper_bgcolor=C["surface"],
        plot_bgcolor=C["surface"],
        colorway=[C["retained"], C["bar"], C["pink"], C["grey"]],
        title=dict(x=0.02, xanchor="left", y=0.965, yanchor="top", font=dict(size=16, color=C["ink"], family=FONT_FAMILY),
                   subtitle=dict(font=dict(size=13, color=C["ink_secondary"]))),
        margin=dict(l=28, r=48, t=104, b=72),
        xaxis=_axis,
        yaxis={**_axis, "showgrid": True, "gridcolor": C["grid"], "showline": False, "ticks": ""},
        legend=dict(orientation="h", x=0, xanchor="left", y=1.0, yanchor="bottom",
                    font=dict(color=C["label_green"], size=12), title_text=""),
        hoverlabel=dict(bgcolor=C["surface"], bordercolor=C["grid"], font=dict(family=FONT_FAMILY, color=C["ink"], size=12)),
        bargap=0.35,
    )
)
pio.templates.default = "plotly_white+churn"
try:  # stop "$" amounts being typeset as LaTeX in static (kaleido) exports
    pio.defaults.mathjax = False
except AttributeError:
    pass

FEATURE_LABELS = {
    "tenure": "Tenure (months)", "MonthlyCharges": "Monthly charges", "TotalCharges": "Total charges",
    "AddOnCount": "Number of add-ons", "AutoPay": "Automatic payment", "SeniorCitizen": "Senior citizen",
    "PaperlessBilling": "Paperless billing", "PaymentMethod": "Payment method", "InternetService": "Internet service",
    "OnlineSecurity": "Online security", "TechSupport": "Tech support", "OnlineBackup": "Online backup",
    "DeviceProtection": "Device protection", "StreamingTV": "Streaming TV", "StreamingMovies": "Streaming movies",
    "PhoneService": "Phone service", "MultipleLines": "Multiple lines",
    "tenure_band": "Tenure band", "price_band": "Price band", "gender": "Gender", "Partner": "Partner",
    "Dependents": "Dependents", "Contract": "Contract type",
}


def _humanize(label: str) -> str:
    """'PaymentMethod = Electronic check' -> 'Payment method = Electronic check'."""
    for raw, nice in sorted(FEATURE_LABELS.items(), key=lambda kv: -len(kv[0])):
        if label.startswith(raw):
            return nice + label[len(raw):]
    return label


def _finish(fig: go.Figure, title: str, subtitle: str, height: int = 420) -> go.Figure:
    # "&#36;" renders as "$" but stops plotly.js reading "$...$" pairs as LaTeX.
    title, subtitle = title.replace("$", "&#36;"), subtitle.replace("$", "&#36;")
    if "<br>" in subtitle and fig.layout.margin.t in (None, 104):
        fig.update_layout(margin_t=124)
    fig.update_layout(title=dict(text=f"<b>{title}</b>", subtitle=dict(text=subtitle)), height=height)
    return fig


def _pct(x: float, digits: int = 1) -> str:
    return f"{x * 100:.{digits}f}%"


def _money(x: float) -> str:
    if abs(x) >= 1_000_000:
        return f"${x / 1_000_000:,.2f}M"
    return f"${x / 1000:,.1f}K" if abs(x) >= 1000 else f"${x:,.0f}"


def _overall_line(fig: go.Figure, rate: float, **kwargs) -> None:
    fig.add_vline(
        x=rate, line=dict(color=C["reference"], width=1, dash="dot"),
        annotation=dict(text=f"Overall {_pct(rate)}", font=dict(size=11, color=C["ink_secondary"]), yanchor="bottom"),
        annotation_position="top", **kwargs,
    )


# --------------------------------------------------------------------------
# Q1 - Size of the problem
# --------------------------------------------------------------------------
def outcome_mix_chart(df: pd.DataFrame) -> go.Figure:
    """100% stacked bars: share of customers vs share of monthly revenue."""
    mix = an.outcome_mix(df)
    k = an.headline_kpis(df)
    rows = ["Monthly revenue", "Customers"]
    fig = go.Figure()
    for outcome in ["Retained", "Churned"]:
        values = [mix.loc[outcome, "Revenue"], mix.loc[outcome, "Customers"]]
        fig.add_bar(
            y=rows, x=values, name=outcome, orientation="h",
            marker=dict(color=OUTCOME_COLORS[outcome], line=dict(color=C["surface"], width=2)),
            text=[f"{outcome} {_pct(v)}" for v in values], textposition="inside", insidetextanchor="middle",
            textfont=dict(color="white", size=13),
            hovertemplate="%{y}: %{x:.1%} " + outcome.lower() + "<extra></extra>",
        )
    fig.update_layout(barmode="stack", bargap=0.45, showlegend=True, legend_traceorder="normal")
    fig.update_xaxes(tickformat=".0%", range=[0, 1], showline=False, showgrid=True, gridcolor=C["grid"])
    fig.update_yaxes(showgrid=False)
    return _finish(
        fig, "Customer and Revenue Mix by Outcome",
        f"Churners are {_pct(k['churn_rate'])} of customers but {_pct(k['mrr_lost_share'])} of monthly revenue "
        f"({_money(k['mrr_lost'])}/month, ≈{_money(k['annualised_lost'])} a year)",
        300,
    )


# --------------------------------------------------------------------------
# Q2 - Lifecycle trend
# --------------------------------------------------------------------------
def tenure_trend_chart(df: pd.DataFrame) -> go.Figure:
    curve = an.tenure_curve(df)
    bands = an.tenure_trend(df)
    overall = df["churn_flag"].mean()
    first = bands.iloc[0]
    fig = go.Figure()
    fig.add_scatter(
        x=curve["tenure"], y=curve["smoothed_rate"], mode="lines", name="Churn rate (3-month rolling)",
        line=dict(color=C["retained"], width=2.5, shape="spline", smoothing=0.6),
        customdata=curve[["customers", "churn_rate"]],
        hovertemplate="Tenure %{x} months<br>Rolling churn rate: %{y:.1%}<br>"
                      "This month: %{customdata[1]:.1%} of %{customdata[0]:,} customers<extra></extra>",
    )
    fig.add_hline(y=overall, line=dict(color=C["reference"], width=1, dash="dot"),
                  annotation=dict(text=f"Overall {_pct(overall)}", font=dict(size=11, color=C["ink_secondary"])),
                  annotation_position="top right")
    fig.add_vrect(x0=0, x1=12, fillcolor=C["churned"], opacity=0.07, line_width=0,
                  annotation=dict(text="First year", font=dict(size=11, color=C["ink_secondary"])),
                  annotation_position="top left")
    fig.update_xaxes(title="Tenure (months with the company)", range=[0, 72], dtick=12)
    fig.update_yaxes(title="Churn rate", tickformat=".0%", rangemode="tozero")
    fig.update_layout(showlegend=False, hovermode="x unified")
    return _finish(
        fig, "Churn Rate by Customer Tenure",
        f"{_pct(first['churn_rate'])} of customers in their first 6 months churn, falling to "
        f"{_pct(bands.iloc[-1]['churn_rate'])} after 5 years: the risk is front-loaded",
    )


# --------------------------------------------------------------------------
# Q3 - Contract, billing and service terms
# --------------------------------------------------------------------------
DRIVER_LABELS = {
    "Contract": "Contract Type",
    "PaymentMethod": "Payment Method",
    "InternetService": "Internet Service",
    "PaperlessBilling": "Paperless Billing",
}


def rate_bar_chart(df: pd.DataFrame, column: str, title: str | None = None, subtitle: str | None = None,
                   height: int = 360) -> go.Figure:
    """Ranked churn-rate bars; the riskiest level is highlighted, the rest muted."""
    t = an.churn_rate_by(df, column).sort_values("churn_rate")
    top = t.iloc[-1]
    colors = [C["churned"] if lvl == top["level"] else C["muted"] for lvl in t["level"]]
    fig = go.Figure(go.Bar(
        y=t["level"].astype(str), x=t["churn_rate"], orientation="h",
        marker=dict(color=colors, cornerradius=4),
        text=[f"{_pct(r)}  ·  {n:,} customers" for r, n in zip(t["churn_rate"], t["customers"])],
        textposition="outside", textfont=dict(color=C["ink"], size=12), cliponaxis=False,
        customdata=t[["customers", "churned", "mrr_lost"]],
        hovertemplate="%{y}<br>Churn rate: %{x:.1%}<br>Customers: %{customdata[0]:,}<br>"
                      "Churned: %{customdata[1]:,}<br>Lost revenue: $%{customdata[2]:,.0f}/month<extra></extra>",
    ))
    _overall_line(fig, df["churn_flag"].mean())
    fig.update_xaxes(tickformat=".0%", range=[0, min(1, t["churn_rate"].max() * 1.6)], showgrid=True, gridcolor=C["grid"], showline=False)
    fig.update_yaxes(showgrid=False)
    return _finish(
        fig,
        title or f"Churn Rate by {DRIVER_LABELS.get(column, column)}",
        subtitle or f"{top['level']} churns at {_pct(top['churn_rate'])}, {top['lift']:.1f}× the average",
        height,
    )


def drivers_panel(df: pd.DataFrame) -> go.Figure:
    """Small multiples of churn rate across the four commercial terms."""
    cols = list(DRIVER_LABELS)
    fig = make_subplots(rows=2, cols=2, subplot_titles=[DRIVER_LABELS[c] for c in cols],
                        horizontal_spacing=0.22, vertical_spacing=0.2)
    overall = df["churn_flag"].mean()
    tables = {c: an.churn_rate_by(df, c).sort_values("churn_rate") for c in cols}
    xmax = max(t["churn_rate"].max() for t in tables.values()) * 1.45
    for i, c in enumerate(cols):
        t = tables[c]
        r, k = divmod(i, 2)
        colors = [C["churned"] if v == t["churn_rate"].max() else C["muted"] for v in t["churn_rate"]]
        fig.add_bar(
            y=t["level"].astype(str), x=t["churn_rate"], orientation="h", row=r + 1, col=k + 1,
            marker=dict(color=colors, cornerradius=4), showlegend=False,
            text=[_pct(v) for v in t["churn_rate"]], textposition="outside", cliponaxis=False,
            textfont=dict(color=C["ink"], size=12), customdata=t[["customers"]],
            hovertemplate="%{y}<br>Churn rate: %{x:.1%}<br>Customers: %{customdata[0]:,}<extra></extra>",
        )
        fig.add_vline(x=overall, line=dict(color=C["reference"], width=1, dash="dot"), row=r + 1, col=k + 1)
    fig.update_xaxes(tickformat=".0%", range=[0, xmax], showgrid=True, gridcolor=C["grid"], showline=False)
    fig.update_yaxes(showgrid=False)
    fig.update_annotations(font=dict(size=13, color=C["ink"]))
    tops = [tables[c].iloc[-1] for c in ["Contract", "PaymentMethod", "InternetService"]]
    highlights = ", ".join(f"{t['level']} ({_pct(t['churn_rate'])})" for t in tops)
    return _finish(
        fig, "Churn Rate by Contract, Payment, Internet and Billing",
        f"Highest-risk terms: {highlights}, against a {_pct(overall)} average (dotted line)",
        560,
    )


# --------------------------------------------------------------------------
# Q4 - Add-on services
# --------------------------------------------------------------------------
ADDON_LABELS = {
    "OnlineSecurity": "Online security", "TechSupport": "Tech support", "OnlineBackup": "Online backup",
    "DeviceProtection": "Device protection", "StreamingTV": "Streaming TV", "StreamingMovies": "Streaming movies",
}


def addon_dumbbell_chart(df: pd.DataFrame) -> go.Figure:
    t = an.addon_impact(df).dropna().iloc[::-1]
    if t.empty:
        return _finish(go.Figure(), "Churn Rate With vs Without Add-on Services",
                       "No internet customers (or no variation) in the current selection", 200)
    labels = t["addon"].map(ADDON_LABELS)
    fig = go.Figure()
    for (_, row), label in zip(t.iterrows(), labels):
        fig.add_scatter(x=[row["rate_with"], row["rate_without"]], y=[label, label], mode="lines",
                        line=dict(color=C["axis"], width=2), showlegend=False, hoverinfo="skip")
    for key, name, color, n in [("rate_without", "Without the add-on", C["churned"], "n_without"),
                                ("rate_with", "With the add-on", C["retained"], "n_with")]:
        fig.add_scatter(
            x=t[key], y=labels, mode="markers+text", name=name,
            marker=dict(color=color, size=13, line=dict(color=C["surface"], width=2)),
            text=[_pct(v, 0) for v in t[key]],
            textposition="middle right" if key == "rate_without" else "middle left",
            textfont=dict(color=C["ink"], size=11), customdata=t[[n, "gap_pts"]],
            hovertemplate="%{y} · " + name.lower() + "<br>Churn rate: %{x:.1%}<br>Customers: %{customdata[0]:,}"
                          "<br>Gap: %{customdata[1]:.0f} pts<extra></extra>",
        )
    best = t.iloc[-1]
    fig.update_xaxes(tickformat=".0%", range=[0.05, 0.5], showgrid=True, gridcolor=C["grid"], showline=False,
                     title="Churn rate (internet customers only)")
    fig.update_yaxes(showgrid=False)
    return _finish(
        fig, "Churn Rate With vs Without Add-on Services",
        f"{ADDON_LABELS[best['addon']]} subscribers churn at {_pct(best['rate_with'])} vs "
        f"{_pct(best['rate_without'])} without.<br>Streaming add-ons make almost no difference",
        440,
    )


# --------------------------------------------------------------------------
# Q5 - Price / distribution analysis
# --------------------------------------------------------------------------
def distribution_chart(df: pd.DataFrame, column: str, label: str, bin_width: float,
                       title: str, subtitle: str | None = None, money: bool = False) -> go.Figure:
    """Overlaid frequency polygons (share of each group), with group medians."""
    edges = np.arange(0, df[column].max() + bin_width, bin_width)
    centers = (edges[:-1] + edges[1:]) / 2
    fig = go.Figure()
    medians = {}
    for outcome, flag in [("Retained", 0), ("Churned", 1)]:
        values = df.loc[df["churn_flag"].eq(flag), column]
        counts, _ = np.histogram(values, bins=edges)
        share = counts / counts.sum()
        color = OUTCOME_COLORS[outcome]
        medians[outcome] = values.median()
        fig.add_scatter(
            x=centers, y=share, name=outcome, mode="lines", line=dict(color=color, width=2, shape="spline", smoothing=0.5),
            hovertemplate=f"{outcome}<br>{label}: %{{x:,.0f}}<br>Share of group: %{{y:.1%}}<extra></extra>",
        )
    low = min(medians, key=medians.get)
    for outcome, value in medians.items():
        fmt = f"${value:,.0f}" if money else f"{value:,.0f}"
        # Labels point away from each other so they never overlap.
        fig.add_vline(x=value, line=dict(color=OUTCOME_COLORS[outcome], width=1.5, dash="dash"),
                      annotation=dict(text=f"{outcome} median {fmt}", font=dict(size=11, color=C["ink"]),
                                      bgcolor="rgba(252,242,231,0.9)"),
                      annotation_position="top left" if outcome == low else "top right")
    fig.update_xaxes(title=label, tickprefix="$" if money else "", range=[max(0, df[column].min() - bin_width), edges[-1]])
    fig.update_yaxes(title="Share of customers in group", tickformat=".0%", rangemode="tozero")
    fig.update_layout(hovermode="x unified")
    if subtitle is None:
        fmt = (lambda v: f"${v:,.0f}") if money else (lambda v: f"{v:,.0f}")
        subtitle = f"Median: {fmt(medians['Churned'])} churned vs {fmt(medians['Retained'])} retained"
    return _finish(fig, title, subtitle)


def price_chart(df: pd.DataFrame) -> go.Figure:
    return distribution_chart(
        df, "MonthlyCharges", "Monthly charge", 5, "Monthly Charge Distribution by Outcome", money=True,
        subtitle=(f"Churners cluster at $70–$105/month.<br>The median churner pays "
                  f"${df.loc[df.churn_flag.eq(1), 'MonthlyCharges'].median():,.0f} vs "
                  f"${df.loc[df.churn_flag.eq(0), 'MonthlyCharges'].median():,.0f} for retained customers"),
    )


def price_band_chart(df: pd.DataFrame) -> go.Figure:
    t = an.price_band_rates(df)
    top = t.loc[t["churn_rate"].idxmax()]
    fig = go.Figure(go.Bar(
        x=t["price_band"].astype(str), y=t["churn_rate"],
        marker=dict(color=[C["churned"] if b == top["price_band"] else C["muted"] for b in t["price_band"]], cornerradius=4),
        text=[_pct(v) for v in t["churn_rate"]], textposition="outside", cliponaxis=False,
        textfont=dict(color=C["ink"]), customdata=t[["customers"]],
        hovertemplate="%{x}<br>Churn rate: %{y:.1%}<br>Customers: %{customdata[0]:,}<extra></extra>",
    ))
    fig.update_yaxes(tickformat=".0%", range=[0, t["churn_rate"].max() * 1.25], title="Churn rate")
    fig.update_xaxes(title="Monthly charge band")
    return _finish(fig, "Churn Rate by Monthly Price Band",
                   f"{top['price_band']} churns most ({_pct(top['churn_rate'])})", 440)


# --------------------------------------------------------------------------
# Q6 - Segments holding the churned revenue
# --------------------------------------------------------------------------
def segment_heatmap(df: pd.DataFrame) -> go.Figure:
    rate, count = an.segment_matrix(df, "Contract", "InternetService")
    text = [[f"<b>{_pct(r)}</b><br>{int(n):,} customers" for r, n in zip(rr, nn)]
            for rr, nn in zip(rate.values, count.values)]
    top_val = np.nanmax(rate.values)
    fig = go.Figure(go.Heatmap(
        z=rate.values, x=[str(c) for c in rate.columns], y=[str(i) for i in rate.index],
        text=text, texttemplate="%{text}", textfont=dict(size=12),
        colorscale=[[i / (len(SEQUENTIAL_BLUE) - 1), c] for i, c in enumerate(SEQUENTIAL_BLUE)],
        zmin=0, zmax=float(np.ceil(top_val * 10) / 10), xgap=2, ygap=2,
        colorbar=dict(title=dict(text="Churn rate", font=dict(size=11, color=C["ink_secondary"])),
                      tickformat=".0%", thickness=10, outlinewidth=0, tickfont=dict(color=C["tick"], size=11)),
        hovertemplate="%{y} · %{x}<br>Churn rate: %{z:.1%}<extra></extra>",
    ))
    fig.update_xaxes(title="Internet service", showline=False, ticks="")
    fig.update_yaxes(autorange="reversed", showgrid=False)
    r, c = np.unravel_index(np.nanargmax(rate.values), rate.shape)
    answer = f"{rate.index[r]} + {rate.columns[c]} churns at {_pct(rate.values[r, c])}"
    if "Two year" in rate.index and rate.shape[0] > 1:
        answer += f"; no 2-year segment exceeds {_pct(np.nanmax(rate.loc['Two year'].values), 0)}"
    return _finish(fig, "Churn Rate by Contract and Internet Service", answer, 400)


def top_segments_chart(df: pd.DataFrame, limit: int = 8) -> go.Figure:
    t = an.top_revenue_segments(df, limit=limit, min_customers=min(50, max(1, len(df) // 50))).iloc[::-1]
    lead = t.iloc[-1]
    fig = go.Figure(go.Bar(
        y=t["segment"], x=t["mrr_lost"], orientation="h",
        marker=dict(color=[C["churned"] if s == lead["segment"] else C["muted"] for s in t["segment"]], cornerradius=4),
        text=[f"{_money(v)}  ·  {_pct(s, 0)} of lost revenue" for v, s in zip(t["mrr_lost"], t["share_of_lost"])],
        textposition="outside", cliponaxis=False, textfont=dict(color=C["ink"], size=12),
        customdata=t[["customers", "churn_rate"]],
        hovertemplate="%{y}<br>Lost revenue: $%{x:,.0f}/month<br>Customers: %{customdata[0]:,}"
                      "<br>Churn rate: %{customdata[1]:.1%}<extra></extra>",
    ))
    fig.update_xaxes(tickprefix="$", tickformat="~s", range=[0, t["mrr_lost"].max() * 1.55],
                     showgrid=True, gridcolor=C["grid"], showline=False, title="Monthly charges of churned customers")
    fig.update_yaxes(showgrid=False, tickfont=dict(size=11))
    return _finish(
        fig, "Top Segments by Churned Monthly Revenue",
        f"One segment ({lead['segment']}) holds {_pct(lead['share_of_lost'], 0)} of all lost monthly revenue "
        f"with a {_pct(lead['churn_rate'], 0)} churn rate",
        460,
    )


# --------------------------------------------------------------------------
# Q7 - Correlation analysis
# --------------------------------------------------------------------------
def correlation_chart(df: pd.DataFrame, limit: int = 12) -> go.Figure:
    t = an.churn_correlations(df, limit=limit).iloc[::-1]
    t["feature"] = t["feature"].map(_humanize)
    pos, neg = DIVERGING[-1][1], DIVERGING[0][1]
    fig = go.Figure()
    for name, mask, color in [("Higher churn", t["correlation"] > 0, pos), ("Lower churn", t["correlation"] <= 0, neg)]:
        sub = t[mask]
        fig.add_bar(
            y=sub["feature"], x=sub["correlation"], orientation="h", name=name,
            marker=dict(color=color, cornerradius=4), text=[f"{v:+.2f}" for v in sub["correlation"]],
            textposition="outside", cliponaxis=False, textfont=dict(color=C["ink"], size=11),
            hovertemplate="%{y}<br>Correlation with churn: %{x:+.3f}<extra></extra>",
        )
    lim = t["correlation"].abs().max() * 1.3
    fig.update_xaxes(range=[-lim, lim], zeroline=True, zerolinecolor=C["axis"], showgrid=True, gridcolor=C["grid"],
                     showline=False, title="Correlation with churn (point-biserial r)")
    fig.update_yaxes(showgrid=False, categoryorder="array", categoryarray=t["feature"].tolist(), tickfont=dict(size=11))
    fig.update_layout(barmode="overlay")
    top = t.iloc[-1]
    return _finish(fig, "Attributes Most Correlated with Churn",
                   f"Strongest risk signal: {top['feature']} (r = {top['correlation']:+.2f}).<br>"
                   f"Tenure and long contracts are the strongest protective signals", 500)


def numeric_correlation_heatmap(df: pd.DataFrame) -> go.Figure:
    m = an.numeric_correlation_matrix(df)
    names = [FEATURE_LABELS.get(c, c) for c in m.columns]
    fig = go.Figure(go.Heatmap(
        z=m.values, x=names, y=names, zmin=-1, zmax=1, colorscale=DIVERGING, xgap=2, ygap=2,
        text=np.round(m.values, 2), texttemplate="%{text:.2f}", textfont=dict(size=12),
        colorbar=dict(thickness=10, outlinewidth=0, tickfont=dict(color=C["tick"], size=11)),
        hovertemplate="%{y} × %{x}: %{z:.2f}<extra></extra>",
    ))
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(showline=False, ticks="")
    return _finish(fig, "Correlation Matrix: Numeric Fields",
                   f"Tenure and total charges are collinear (r = {m.loc['tenure', 'TotalCharges']:.2f}).<br>"
                   f"Tenure has the strongest link with churn (r = {m.loc['tenure', 'Churn']:.2f})", 440)


SHORT_MODEL = {"Majority baseline": "Baseline", "Logistic regression": "Logistic",
               "Decision tree (depth 2)": "Tree d2", "Decision tree (depth 5)": "Tree d5",
               "Decision tree (depth 20)": "Tree d20"}

# --------------------------------------------------------------------------
# Q8 - Predictive targeting
# --------------------------------------------------------------------------
def gains_chart(results, model: str = "Logistic regression") -> go.Figure:
    from .modeling import cumulative_gains

    g = cumulative_gains(results, model)
    at20 = g.loc[np.isclose(g["contacted_share"], 0.2), "churners_captured"].iloc[0]
    fig = go.Figure()
    fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random outreach",
                    line=dict(color=C["reference"], width=1.5, dash="dot"), hoverinfo="skip")
    fig.add_scatter(x=g["contacted_share"], y=g["churners_captured"], mode="lines+markers", name=model,
                    line=dict(color=C["retained"], width=2.5), marker=dict(size=8, line=dict(color=C["surface"], width=2)),
                    customdata=g[["lift"]],
                    hovertemplate="Contact top %{x:.0%}<br>Churners reached: %{y:.0%}<br>Lift: %{customdata[0]:.1f}×<extra></extra>")
    fig.add_annotation(x=0.2, y=at20, text=f"Top 20% → {_pct(at20, 0)} of churners", showarrow=True, arrowhead=0,
                       ax=70, ay=55, font=dict(size=12, color=C["ink"]), arrowcolor=C["ink_secondary"])
    fig.update_xaxes(title="Share of customers contacted (highest risk first)", tickformat=".0%", range=[0, 1])
    fig.update_yaxes(title="Share of churners reached", tickformat=".0%", range=[0, 1.02])
    return _finish(fig, "Cumulative Gains: Churners Reached by Outreach Depth",
                   f"Contacting the 20% highest-scored customers reaches {_pct(at20, 0)} of churners, "
                   f"{at20 / 0.2:.1f}× better than random (holdout set)")


def model_metrics_chart(results) -> go.Figure:
    m = results.metrics
    metrics = ["Test accuracy", "Recall", "F1", "ROC AUC"]
    palette = [C["retained"], C["bar"], C["pink"], C["grey"]]
    fig = go.Figure()
    for metric, color in zip(metrics, palette):
        fig.add_bar(x=m["Model"].map(SHORT_MODEL), y=m[metric], name=metric, marker=dict(color=color, cornerradius=3, line=dict(color=C["surface"], width=1)),
                    hovertemplate="%{x}<br>" + metric + ": %{y:.3f}<extra></extra>")
    fig.update_yaxes(tickformat=".0%", range=[0, 1], title="Score on the 20% holdout")
    fig.update_layout(barmode="group", bargap=0.25, bargroupgap=0.06)
    base = m.set_index("Model").loc["Majority baseline"]
    lr = m.set_index("Model").loc["Logistic regression"]
    return _finish(fig, "Model Performance Scorecard",
                   f"Baseline: {_pct(base['Test accuracy'], 0)} accuracy, 0 churners found.<br>"
                   f"Logistic: finds {_pct(lr['Recall'], 0)} of churners (AUC {lr['ROC AUC']:.2f})", 440)


def roc_chart(results) -> go.Figure:
    fig = go.Figure()
    fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random", line=dict(color=C["reference"], dash="dot", width=1.5))
    for name, color in [("Logistic regression", C["retained"]), ("Decision tree (depth 5)", C["churned"])]:
        fpr, tpr, _ = roc_curve(results.y_test, results.probabilities[name])
        auc = results.metrics.set_index("Model").loc[name, "ROC AUC"]
        fig.add_scatter(x=fpr, y=tpr, mode="lines", name=f"{name} (AUC {auc:.2f})", line=dict(color=color, width=2),
                        hovertemplate="FPR %{x:.2f} · TPR %{y:.2f}<extra></extra>")
    fig.update_xaxes(title="False positive rate", range=[0, 1])
    fig.update_yaxes(title="True positive rate", range=[0, 1.02])
    fig.update_layout(legend=dict(x=0.98, xanchor="right", y=0.04, yanchor="bottom", orientation="v",
                                  bgcolor="rgba(252,242,231,0.9)"))
    return _finish(fig, "ROC Curve (Holdout Set)", "Both models rank churners far better than chance", 440)


def confusion_chart(results, model: str = "Logistic regression") -> go.Figure:
    cm = confusion_matrix(results.y_test, results.predictions[model], labels=[0, 1])
    labels = [["Correctly kept", "False alarm"], ["Missed churner", "Caught churner"]]
    text = [[f"<b>{cm[i, j]:,}</b><br>{labels[i][j]}" for j in range(2)] for i in range(2)]
    fig = go.Figure(go.Heatmap(
        z=cm, x=["Predicted: stays", "Predicted: churns"], y=["Actual: stayed", "Actual: churned"],
        text=text, texttemplate="%{text}", colorscale=[[0, SEQUENTIAL_BLUE[0]], [1, SEQUENTIAL_BLUE[-2]]],
        showscale=False, xgap=2, ygap=2, hovertemplate="%{y} · %{x}: %{z:,}<extra></extra>",
    ))
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(showline=False, ticks="", side="top")
    fig.update_layout(margin=dict(t=120))
    return _finish(fig, f"Confusion Matrix · {model.title()}",
                   f"{cm[1, 1]:,} of {cm[1].sum():,} holdout churners caught at the default 0.5 threshold", 440)


def odds_ratio_chart(results, limit: int = 10) -> go.Figure:
    from .modeling import logistic_odds_ratios

    t = logistic_odds_ratios(results, limit=limit).iloc[::-1]
    t["Feature"] = t["Feature"].map(_humanize).str.replace(" (per standard deviation)", " (+1 SD)", regex=False)
    pos, neg = DIVERGING[-1][1], DIVERGING[0][1]
    logs = np.log(t["Odds ratio"])
    fig = go.Figure(go.Bar(
        y=t["Feature"], x=logs, orientation="h",
        marker=dict(color=[pos if v > 0 else neg for v in logs], cornerradius=3),
        text=[f"{v:.2f}×" for v in t["Odds ratio"]], textposition="outside", cliponaxis=False,
        textfont=dict(color=C["ink"], size=11),
        hovertemplate="%{y}<br>Odds ratio: %{text}<extra></extra>",
    ))
    ticks = [0.25, 0.5, 1, 2, 4]
    lim = max(abs(logs).max() * 1.25, np.log(2))
    fig.update_xaxes(tickvals=np.log(ticks), ticktext=[f"{v:g}×" for v in ticks], range=[-lim, lim],
                     zeroline=True, zerolinecolor=C["axis"], showgrid=True, gridcolor=C["grid"], showline=False,
                     title="Odds ratio (log scale; above 1× raises modeled churn odds)")
    fig.update_yaxes(showgrid=False, tickfont=dict(size=11))
    return _finish(fig, "Logistic Regression: Adjusted Odds Ratios",
                   "Adjusted for all other fields. Associations, not causes; charge fields are collinear, so read their signs with care", 480)


def tree_depth_chart(results) -> go.Figure:
    t = results.metrics[results.metrics["Model"].str.startswith("Decision tree")]
    labels = t["Model"].map(SHORT_MODEL)
    fig = go.Figure()
    for metric, color, pos in [("Train accuracy", C["retained"], "top center"), ("Test accuracy", C["churned"], "bottom center")]:
        fig.add_scatter(x=labels, y=t[metric], name=metric, mode="lines+markers+text",
                        line=dict(color=color, width=2), marker=dict(size=9, line=dict(color=C["surface"], width=2)),
                        text=[_pct(v) for v in t[metric]], textposition=pos, textfont=dict(size=11, color=C["ink"]),
                        cliponaxis=False)
    fig.update_xaxes(title="Tree depth", range=[-0.4, len(t) - 0.6])
    fig.update_yaxes(tickformat=".0%", range=[0.6, 1.06], title="Accuracy")
    gap = t.iloc[-1]["Train accuracy"] - t.iloc[-1]["Test accuracy"]
    return _finish(fig, "Decision-Tree Depth vs Accuracy",
                   f"Depth 20: {gap * 100:.0f}-point train/test gap.<br>The deep tree memorises instead of generalising", 440)
