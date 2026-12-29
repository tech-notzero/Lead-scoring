"""
LeadIQ - AI-Based Lead Scoring & Sales Conversion Dashboard.

Business analytics app for a B2B sales pipeline:
  1. Executive Overview   headline KPIs, funnel, monthly trend, channel scorecard (SQL)
  2. Lead Analytics       conversion drivers with interactive filters (EDA)
  3. Model Insights       LR vs Random Forest vs LightGBM, ROC/PR, drivers, gains
  4. Lead Prioritization  open pipeline ranked by model score (Hot/Warm/Cool)
  5. What-If Scoring     score a single lead and compare with the base

Run:  streamlit run app/dashboard.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import database  # noqa: E402
import features as F  # noqa: E402

# ------------------------------------------------------------------ style
PRIMARY = "#0F4C81"      # deep blue
ACCENT = "#F2A900"       # amber
MUTED = "#7F8C99"
DANGER = "#C0392B"
TIER_COLORS = {"Hot": "#C0392B", "Warm": "#F2A900", "Cool": "#5D8AA8"}
MODEL_COLORS = {"Logistic Regression": PRIMARY, "Random Forest": "#2E8B57", "LightGBM": ACCENT}

px.defaults.template = "plotly_white"
px.defaults.color_discrete_sequence = [PRIMARY, ACCENT, "#2E8B57", MUTED]

st.set_page_config(page_title="LeadIQ - Lead Scoring Dashboard", layout="wide")


def money(x: float) -> str:
    return f"${x:,.0f}"


def tier_badge(tier: str) -> str:
    color = TIER_COLORS.get(tier, MUTED)
    return (f'<span style="background:{color};color:#fff;padding:2px 14px;'
            f'border-radius:12px;font-weight:700;font-size:1.1em">{tier}</span>')


# ------------------------------------------------------------------- data
@st.cache_data(show_spinner="Loading lead warehouse...")
def load_all() -> dict:
    leads = database.load_leads()
    return {
        "leads": leads,
        "kpi": database.run_query("kpi_overview"),
        "by_source": database.run_query("conversion_by_source"),
        "monthly": database.run_query("monthly_trend"),
        "funnel_source": database.run_query("funnel_by_source"),
        "comparison": pd.read_csv(ROOT / "outputs" / "model_comparison.csv"),
        "importance": pd.read_csv(ROOT / "outputs" / "feature_importance.csv"),
        "gains": pd.read_csv(ROOT / "outputs" / "gains_table.csv"),
        "roc": pd.read_csv(ROOT / "outputs" / "roc_curves.csv"),
        "pr": pd.read_csv(ROOT / "outputs" / "pr_curves.csv"),
        "metadata": json.loads((ROOT / "models" / "metadata.json").read_text()),
    }


@st.cache_resource(show_spinner=False)
def load_model():
    import joblib
    return joblib.load(ROOT / "models" / "best_model.joblib")


@st.cache_data(show_spinner="Scoring open pipeline...")
def score_open_leads() -> pd.DataFrame:
    open_leads = database.load_open_leads()
    return F.score_frame(load_model(), open_leads).sort_values(
        ["lead_score", "lead_id"], ascending=[False, True]
    ).reset_index(drop=True)


@st.cache_data(show_spinner=False)
def historical_score_distribution() -> pd.Series:
    """Scores of all historical leads (for What-If percentile comparison)."""
    leads = database.load_leads()
    return F.score_frame(load_model(), leads)["lead_score"]


# ------------------------------------------------------------------ sidebar
data = load_all()
leads = data["leads"]
kpi = data["kpi"].iloc[0]

with st.sidebar:
    st.markdown("### LeadIQ")
    st.caption("AI-Based Lead Scoring & Sales Conversion")
    page = st.radio(
        "Navigate",
        ["Executive Overview", "Lead Analytics", "Model Insights",
         "Lead Prioritization", "What-If Scoring"],
        label_visibility="collapsed",
    )
    st.divider()

    st.markdown("**Analytics filters**  \n*apply to the Lead Analytics page*")
    f_source = st.multiselect("Lead source", sorted(leads.lead_source.unique()),
                              default=sorted(leads.lead_source.unique()))
    f_industry = st.multiselect("Industry", sorted(leads.industry.unique()),
                                default=sorted(leads.industry.unique()))
    f_region = st.multiselect("Region", sorted(leads.region.unique()),
                              default=sorted(leads.region.unique()))
    dates = pd.to_datetime(leads.created_date)
    f_dates = st.date_input("Created between",
                            (dates.min().date(), dates.max().date()),
                            min_value=dates.min().date(), max_value=dates.max().date())

    st.divider()
    st.caption(f"Model: {data['metadata']['best_model']} | "
               f"Test AUC {data['metadata']['models'][data['metadata']['best_model']]['roc_auc']:.3f}")


def filtered_leads() -> pd.DataFrame:
    m = (
        leads.lead_source.isin(f_source)
        & leads.industry.isin(f_industry)
        & leads.region.isin(f_region)
        & (dates >= pd.Timestamp(f_dates[0]))
        & (dates <= pd.Timestamp(f_dates[-1]))
    )
    return leads[m]


# ============================================================ 1. OVERVIEW
if page == "Executive Overview":
    st.title("Executive Overview")
    st.caption("Full-funnel performance across the lead warehouse "
               f"({int(kpi.total_leads):,} closed leads, SQL KPI engine)")

    c = st.columns(4)
    with c[0].container(border=True):
        st.metric("Total leads", f"{int(kpi.total_leads):,}")
        st.caption(f"{int(kpi.leads_won):,} won deals")
    with c[1].container(border=True):
        st.metric("Conversion rate", f"{kpi.conversion_rate_pct}%")
        st.caption("lead to closed-won")
    with c[2].container(border=True):
        st.metric("Blended CAC", money(kpi.blended_cac_usd))
        st.caption("marketing spend per won deal")
    with c[3].container(border=True):
        st.metric("Avg sales cycle (won)", f"{kpi.avg_sales_cycle_won_days:.0f} days")
        st.caption("creation to closed-won")

    c = st.columns(4)
    with c[0].container(border=True):
        st.metric("MQL leads", f"{int(kpi.mql_leads):,}")
        st.caption(f"{100 * kpi.mql_leads / kpi.total_leads:.1f}% of all leads")
    with c[1].container(border=True):
        st.metric("SQL leads", f"{int(kpi.sql_leads):,}")
        st.caption(f"{kpi.mql_to_sql_pct}% MQL-to-SQL")
    with c[2].container(border=True):
        st.metric("Avg cost per lead", money(kpi.avg_cost_per_lead_usd))
        st.caption(f"total spend {money(kpi.total_spend_usd)}")
    with c[3].container(border=True):
        st.metric("Sales cycles won vs lost",
                  f"{leads.loc[leads.converted == 1, 'sales_cycle_days'].mean():.0f} / "
                  f"{leads.loc[leads.converted == 0, 'sales_cycle_days'].mean():.0f} days")
        st.caption(f"won deals close "
                   f"{leads.loc[leads.converted == 0, 'sales_cycle_days'].mean() / leads.loc[leads.converted == 1, 'sales_cycle_days'].mean():.1f}x faster")

    left, right = st.columns([3, 2], gap="large")

    with left:
        st.subheader("Monthly lead volume and conversion rate")
        m = data["monthly"]
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_bar(x=m.month, y=m.leads, name="New leads",
                    marker_color=PRIMARY, opacity=0.75)
        fig.add_scatter(x=m.month, y=m.conversion_rate_pct, name="Conversion rate %",
                        mode="lines+markers", line=dict(color=ACCENT, width=3),
                        secondary_y=True)
        fig.update_layout(height=340, legend=dict(orientation="h", y=1.12),
                          margin=dict(t=10, l=10, r=10, b=10))
        fig.update_yaxes(title_text="Leads", secondary_y=False)
        fig.update_yaxes(title_text="Conversion %", secondary_y=True)
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Channel scorecard")
        scorecard = data["by_source"].rename(columns={
            "lead_source": "Source", "leads": "Leads", "won": "Won",
            "conversion_rate_pct": "Conv. rate %", "cost_per_lead_usd": "Cost / lead $",
            "cac_usd": "CAC $", "avg_cycle_won_days": "Cycle (won) d"})
        st.dataframe(
            scorecard,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Conv. rate %": st.column_config.ProgressColumn(
                    "Conv. rate", min_value=0, max_value=40, format="%.1f%%"),
                "Cost / lead $": st.column_config.NumberColumn("Cost / lead", format="$%.0f"),
                "CAC $": st.column_config.NumberColumn("CAC", format="$%.0f"),
                "Cycle (won) d": st.column_config.NumberColumn("Cycle (won)", format="%.0f d"),
            },
        )

    with right:
        st.subheader("Lead funnel")
        fig = go.Figure(go.Funnel(
            y=["Leads", "MQL", "SQL", "Won"],
            x=[int(kpi.total_leads), int(kpi.mql_leads),
               int(kpi.sql_leads), int(kpi.leads_won)],
            textinfo="value+percent initial",
            marker=dict(color=[PRIMARY, "#2E6F95", "#5D8AA8", ACCENT]),
            connector=dict(line=dict(color=MUTED, width=1)),
        ))
        fig.update_layout(height=340, margin=dict(t=10, l=10, r=10, b=10))
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("CAC vs conversion rate")
        src = data["by_source"]
        fig = px.scatter(
            src, x="cac_usd", y="conversion_rate_pct", size="leads",
            color="lead_source", text="lead_source", size_max=42,
            labels={"cac_usd": "CAC ($ per won deal)", "conversion_rate_pct": "Conversion rate (%)"}
        )
        fig.update_traces(textposition="top center", textfont_size=10)
        fig.update_layout(height=340, showlegend=False,
                          margin=dict(t=10, l=10, r=10, b=10))
        st.plotly_chart(fig, use_container_width=True)

    st.info(
        "Webinar (33.5%) and Referral (32.7%) leads convert well above the 22% blended "
        "rate and also carry the lowest CAC ($209-$297 per won deal). Trade Show leads "
        "convert well (26.0%) but at $1,517 CAC, while Cold Call combines 1,366 leads, "
        "the worst conversion (12.9%) and the highest CAC ($1,912) - re-allocating "
        "cold-call budget toward referral and webinar programs is the clearest ROI lever.",
        icon=None,
    )

# ============================================================ 2. ANALYTICS
elif page == "Lead Analytics":
    st.title("Lead Analytics")
    st.caption("Conversion drivers across channels, firmographics and engagement "
               "(respects the sidebar filters)")
    flt = filtered_leads()
    if flt.empty:
        st.warning("No leads match the current filters.")
        st.stop()
    st.markdown(
        f"**{len(flt):,} leads** in view | conversion rate "
        f"**{100 * flt.converted.mean():.1f}%** | "
        f"avg cost per lead **{money(flt.marketing_cost_usd.mean())}**"
    )

    st.subheader("Conversion rate by attribute")
    c = st.columns(3)
    for col, feature, title in [
        (c[0], "lead_source", "Lead source"),
        (c[1], "job_seniority", "Job seniority"),
        (c[2], "company_size", "Company size"),
    ]:
        grp = (flt.groupby(feature).converted.agg(["mean", "size"])
               .reset_index().rename(columns={"mean": "rate", "size": "n"}))
        if feature != "company_size":
            grp = grp.sort_values("rate")
        fig = px.bar(grp, x="rate", y=feature, orientation="h", text="n",
                    labels={"rate": "Conversion rate", feature: title, "n": "leads"})
        fig.update_traces(texttemplate="leads: %{text}", textposition="outside",
                          marker_color=PRIMARY)
        fig.update_xaxes(tickformat=".0%")
        fig.update_layout(height=300, showlegend=False,
                          margin=dict(t=30, l=10, r=10, b=10), yaxis_title=None)
        with col:
            st.markdown(f"**{title}**")
            st.plotly_chart(fig, use_container_width=True)

    st.subheader("Engagement: won vs lost leads")
    c = st.columns(4)
    metrics = [("emails_opened", "Emails opened"), ("pages_viewed", "Pages viewed"),
               ("time_on_site_minutes", "Time on site (min)"),
               ("monthly_website_visits", "Monthly visits")]
    plot = flt.assign(outcome=np.where(flt.converted == 1, "Won", "Lost"))
    for (col, title), box in zip(metrics, c):
        fig = px.box(plot, x="outcome", y=col, color="outcome",
                    color_discrete_map={"Won": "#2E8B57", "Lost": MUTED})
        fig.update_layout(height=260, showlegend=False, margin=dict(t=30, l=10, r=10, b=10))
        fig.update_xaxes(title=None)
        with box:
            st.markdown(f"**{title}**")
            st.plotly_chart(fig, use_container_width=True)

    st.markdown(
        "Intent behaviours separate winners from losers: won leads open roughly "
        f"{flt.loc[flt.converted == 1, 'emails_opened'].mean() / flt.loc[flt.converted == 0, 'emails_opened'].mean():.1f}x "
        "more emails and request demos far more often."
    )

    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Sales-cycle distribution by outcome")
        fig = px.box(plot, x="outcome", y="sales_cycle_days", color="outcome",
                     color_discrete_map={"Won": "#2E8B57", "Lost": MUTED})
        fig.update_layout(height=300, showlegend=False, margin=dict(t=10, l=10, r=10, b=10))
        st.plotly_chart(fig, use_container_width=True)

    with right:
        st.subheader("Funnel quality by channel")
        fs = data["funnel_source"].set_index("lead_source").loc[
            data["by_source"].lead_source].reset_index()
        fig = px.bar(fs, x="lead_source", y=["mql_rate_pct", "mql_to_sql_pct", "sql_to_won_pct"],
                     barmode="group", labels={"value": "Rate (%)", "variable": "Funnel step"})
        fig.update_layout(height=300, legend=dict(orientation="h", y=1.15),
                          margin=dict(t=10, l=10, r=10, b=10))
        fig.for_each_trace(lambda t: t.update(
            name={"mql_rate_pct": "Lead to MQL", "mql_to_sql_pct": "MQL to SQL",
                  "sql_to_won_pct": "SQL to Won"}[t.name]))
        st.plotly_chart(fig, use_container_width=True)

# ======================================================== 3. MODEL INSIGHTS
elif page == "Model Insights":
    st.title("Model Insights")
    meta = data["metadata"]
    st.caption(
        f"Best model: **{meta['best_model']}** - selected by hold-out ROC-AUC | "
        f"trained on {meta['dataset']['n_train']:,} leads, tested on {meta['dataset']['n_test']:,}"
    )

    st.subheader("Model comparison")
    comp = data["comparison"].reset_index()
    st.dataframe(
        comp,
        use_container_width=True, hide_index=True,
        column_config={
            "cv_auc_mean": st.column_config.NumberColumn("CV AUC (5-fold)", format="%.4f"),
            "cv_auc_std": st.column_config.NumberColumn("CV AUC std", format="%.4f"),
            "roc_auc": st.column_config.NumberColumn("Test ROC-AUC", format="%.4f"),
            "pr_auc": st.column_config.NumberColumn("Test PR-AUC", format="%.4f"),
            "brier": st.column_config.NumberColumn("Brier", format="%.4f"),
            "log_loss": st.column_config.NumberColumn("Log loss", format="%.4f"),
            "precision": st.column_config.NumberColumn("Precision @0.5", format="%.3f"),
            "recall": st.column_config.NumberColumn("Recall @0.5", format="%.3f"),
            "f1": st.column_config.NumberColumn("F1 @0.5", format="%.3f"),
        },
    )
    st.markdown(
        "The three models are statistically close on this dataset: the interpretable "
        "logistic baseline edges out the tree ensembles, which tend to over-fit the "
        "funnel noise of B2B pipelines. The pipeline design makes swapping models a "
        "one-line change."
    )

    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("ROC curves")
        fig = px.line(data["roc"], x="fpr", y="tpr", color="model",
                      color_discrete_map=MODEL_COLORS, labels={"fpr": "False positive rate",
                                                               "tpr": "True positive rate"})
        fig.add_shape(type="line", x0=0, x1=1, y0=0, y1=1, line=dict(dash="dash", color=MUTED))
        fig.update_layout(height=340, margin=dict(t=10, l=10, r=10, b=10))
        st.plotly_chart(fig, use_container_width=True)
    with right:
        st.subheader("Precision-recall curves")
        fig = px.line(data["pr"], x="recall", y="precision", color="model",
                      color_discrete_map=MODEL_COLORS,
                      labels={"recall": "Recall", "precision": "Precision"})
        fig.add_hline(y=meta["dataset"]["positive_rate"], line_dash="dash",
                      line_color=MUTED, annotation_text="baseline")
        fig.update_layout(height=340, margin=dict(t=10, l=10, r=10, b=10))
        st.plotly_chart(fig, use_container_width=True)

    left, right = st.columns([2, 3], gap="large")
    with left:
        st.subheader("Top conversion drivers")
        top = data["importance"].head(15).copy()
        if top["coefficient"].notna().any():
            top["effect"] = np.where(top["coefficient"] >= 0,
                                      "raises conversion", "lowers conversion")
            fig = px.bar(top, x="importance", y="feature", orientation="h",
                         color="effect", color_discrete_map={
                             "raises conversion": "#2E8B57",
                             "lowers conversion": DANGER})
            fig.update_layout(legend=dict(orientation="h", y=1.05))
        else:
            fig = px.bar(top[::-1], x="importance", y="feature", orientation="h")
        fig.update_layout(height=460, showlegend=True, yaxis_title=None,
                          margin=dict(t=10, l=10, r=10, b=10))
        st.plotly_chart(fig, use_container_width=True)
    with right:
        st.subheader("Prioritization value: cumulative gains")
        st.markdown(
            f"Contacting the **top 20%** of scored leads captures "
            f"**{meta['business_value']['top20_capture_pct']}%** of all won deals "
            f"({meta['business_value']['lift_top20']}x better than random order). "
            f"The top decile converts at "
            f"**{meta['business_value']['top_decile_conversion_pct']}%** vs a "
            f"{meta['business_value']['baseline_conversion_pct']}% baseline."
        )
        g = data["gains"]
        fig = px.area(g, x="leads_pct", y="capture_pct", markers=True,
                      labels={"leads_pct": "% of leads contacted (ranked by score)",
                              "capture_pct": "% of won deals captured"})
        fig.add_shape(type="line", x0=0, x1=100, y0=0, y1=100,
                      line=dict(dash="dash", color=MUTED))
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(
            g[["decile", "leads", "won", "avg_score", "conversion_rate", "lift", "capture_pct"]]
            .rename(columns={"decile": "Decile", "leads": "Leads", "won": "Won",
                             "avg_score": "Avg score", "conversion_rate": "Conv. rate %",
                             "lift": "Lift", "capture_pct": "Cum. capture %"}),
            use_container_width=True, hide_index=True, height=320,
        )

# ==================================================== 4. LEAD PRIORITIZATION
elif page == "Lead Prioritization":
    st.title("Lead Prioritization")
    st.caption("Open pipeline (outcome unknown) ranked by model score - work the Hot tier first")

    scored = score_open_leads()
    tiers = scored.priority_tier.value_counts().reindex(F.TIER_ORDER).fillna(0).astype(int)
    expected = scored.conversion_probability.sum()

    c = st.columns(5)
    with c[0].container(border=True):
        st.metric("Open leads", f"{len(scored):,}")
    with c[1].container(border=True):
        st.metric("Expected wins", f"{expected:.0f}")
        st.caption("sum of probabilities")
    with c[2].container(border=True):
        st.metric("Hot", f"{tiers['Hot']:,}")
        st.caption("score >= 70")
    with c[3].container(border=True):
        st.metric("Warm", f"{tiers['Warm']:,}")
        st.caption("score 40-69")
    with c[4].container(border=True):
        st.metric("Cool", f"{tiers['Cool']:,}")
        st.caption("score < 40")

    left, right = st.columns([2, 3], gap="large")
    with left:
        st.subheader("Priority tiers")
        fig = px.pie(scored, names="priority_tier", hole=0.6,
                    color="priority_tier", color_discrete_map=TIER_COLORS,
                    category_orders={"priority_tier": F.TIER_ORDER})
        fig.update_traces(textinfo="value+percent")
        fig.update_layout(height=280, margin=dict(t=10, l=10, r=10, b=10),
                          showlegend=True, legend=dict(orientation="h", y=-0.1))
        st.plotly_chart(fig, use_container_width=True)
    with right:
        st.subheader("Where the Hot leads come from")
        hot = (scored.assign(hot=(scored.priority_tier == "Hot").astype(int))
               .groupby("lead_source").agg(open_leads=("lead_id", "count"),
                                           hot_leads=("hot", "sum")))
        hot["hot_share_pct"] = (100 * hot.hot_leads / hot.hot_leads.sum()).round(1)
        fig = px.bar(hot.reset_index(), x="lead_source", y="hot_share_pct",
                     labels={"hot_share_pct": "Share of Hot tier (%)"})
        fig.update_layout(height=280, margin=dict(t=10, l=10, r=10, b=10),
                          xaxis_title=None)
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Ranked worklist")
    st.caption("Sorted by lead score; MQL/SQL show current funnel status. "
               "Download the full list for your CRM.")
    view = scored[[
        "lead_id", "lead_score", "conversion_probability", "priority_tier",
        "lead_source", "industry", "company_size", "job_seniority", "region",
        "mql_qualified", "sql_qualified", "emails_opened", "pages_viewed",
        "requested_demo", "had_discovery_call",
    ]].rename(columns={
        "lead_id": "Lead", "lead_score": "Score", "conversion_probability": "P(win)",
        "priority_tier": "Tier", "lead_source": "Source", "industry": "Industry",
        "company_size": "Size", "job_seniority": "Seniority", "region": "Region",
        "mql_qualified": "MQL", "sql_qualified": "SQL", "emails_opened": "Emails",
        "pages_viewed": "Pages", "requested_demo": "Demo", "had_discovery_call": "Call",
    })
    st.dataframe(
        view, use_container_width=True, hide_index=True, height=520,
        column_config={
            "Score": st.column_config.ProgressColumn("Score", min_value=0, max_value=100,
                                                     format="%.1f"),
            "P(win)": st.column_config.NumberColumn("P(win)", format="%.3f"),
            "Tier": st.column_config.TextColumn("Tier"),
            "MQL": st.column_config.CheckboxColumn("MQL"),
            "SQL": st.column_config.CheckboxColumn("SQL"),
            "Demo": st.column_config.CheckboxColumn("Demo"),
            "Call": st.column_config.CheckboxColumn("Call"),
        },
    )
    st.download_button(
        "Download ranked worklist (CSV)",
        scored.to_csv(index=False).encode(),
        file_name="prioritized_leads.csv",
        mime="text/csv",
        type="primary",
    )

# ======================================================== 5. WHAT-IF SCORING
else:
    st.title("What-If Scoring")
    st.caption("Describe a lead and score it with the production model "
               f"({data['metadata']['best_model']})")

    with st.form("lead_form"):
        c = st.columns(3)
        source = c[0].selectbox("Lead source", sorted(leads.lead_source.unique()))
        industry = c[1].selectbox("Industry", sorted(leads.industry.unique()))
        size = c[2].selectbox("Company size", ["1-10", "11-50", "51-200", "201-500",
                                               "501-1000", "1000+"])
        c = st.columns(3)
        seniority = c[0].selectbox("Job seniority", ["Entry", "Mid", "Senior", "Director", "C-Level"])
        region = c[1].selectbox("Region", sorted(leads.region.unique()))
        visits = c[2].number_input("Monthly website visits", 0, 200, 8)

        c = st.columns(3)
        emails = c[0].number_input("Emails opened", 0, 200, 5)
        pages = c[1].number_input("Pages viewed", 0, 400, 12)
        time_site = c[2].number_input("Time on site (minutes)", 0.0, 180.0, 4.0, 0.5)

        c = st.columns(2)
        demo = c[0].selectbox("Requested demo", [0, 1],
                              format_func=lambda v: "Yes" if v else "No")
        call = c[1].selectbox("Had discovery call", [0, 1],
                              format_func=lambda v: "Yes" if v else "No")
        c = st.columns(3)
        whitepaper = c[0].selectbox("Downloaded whitepaper", [0, 1],
                                     format_func=lambda v: "Yes" if v else "No")
        webinar = c[1].selectbox("Attended webinar", [0, 1],
                                 format_func=lambda v: "Yes" if v else "No")
        verified = c[2].selectbox("Email verified", [0, 1],
                                  format_func=lambda v: "Yes" if v else "No")
        submitted = st.form_submit_button("Score this lead", type="primary")

    if submitted:
        lead = pd.DataFrame([{
            "lead_source": source, "industry": industry, "company_size": size,
            "job_seniority": seniority, "region": region,
            "monthly_website_visits": visits, "emails_opened": emails,
            "pages_viewed": pages, "time_on_site_minutes": time_site,
            "downloaded_whitepaper": whitepaper, "attended_webinar": webinar,
            "had_discovery_call": call, "requested_demo": demo,
            "email_verified": verified,
        }])
        proba = float(load_model().predict_proba(lead[F.FEATURE_COLUMNS])[:, 1][0])
        tier = str(F.assign_tiers(np.array([proba]))[0])
        hist = historical_score_distribution()
        pct = float((hist < 100 * proba).mean() * 100)

        c = st.columns([1, 1, 2])
        with c[0]:
            st.markdown("#### Lead score")
            st.markdown(f"<span style='font-size:3em;font-weight:800;"
                        f"color:{PRIMARY}'>{100 * proba:.1f}</span>"
                        f"<span style='color:{MUTED}'> / 100</span>",
                        unsafe_allow_html=True)
        with c[1]:
            st.markdown("#### Priority tier")
            st.markdown(tier_badge(tier), unsafe_allow_html=True)
            st.markdown(f"P(win) = **{proba:.1%}**")
        with c[2]:
            st.markdown("#### How this lead compares")
            st.markdown(
                f"Scores higher than **{pct:.0f}%** of all historical leads "
                f"(base conversion rate 22%)."
            )
            bar = go.Figure(go.Bar(
                x=["This lead", "Average lead"], y=[100 * proba, 22.0],
                marker_color=[TIER_COLORS[tier], MUTED], width=0.45,
                text=[f"{100 * proba:.1f}", "22.0"], textposition="outside",
            ))
            bar.update_layout(height=230, yaxis_title="P(win) x100",
                              margin=dict(t=20, l=10, r=10, b=10), showlegend=False)
            st.plotly_chart(bar, use_container_width=True)

        st.subheader("Global drivers to watch")
        st.markdown(
            "The model's strongest signals overall (green raises conversion, "
            "red lowers it): "
            + ", ".join(f"**{f}**" for f in data["importance"].feature.head(5))
        )
    else:
        st.info("Fill in the lead profile and press Score to see its probability, "
                "priority tier and percentile against historical leads.", icon=None)
