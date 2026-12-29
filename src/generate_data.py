#!/usr/bin/env python3
"""
Synthetic B2B lead generator for the Lead Scoring project.

Produces two files:

  data/leads.csv       ~10,000 CLOSED leads (outcome known) -> training + KPI analytics
  data/open_leads.csv   1,200 OPEN leads (outcome unknown)  -> live prioritization demo

Generation model
----------------
1. Every lead gets a latent "intent" (gamma-distributed) that drives all
   engagement counters (visits, email opens, page views, whitepaper
   downloads, webinar attendance, discovery calls, demo requests).
2. A logistic conversion model combines channel quality, seniority,
   company size, industry, region and engagement into a lead-quality logit.
3. Funnel stages (MQL -> SQL -> won) are nested Bernoulli draws on that
   logit, so the CRM funnel and the final outcome are consistent.
4. The "won" intercept is auto-calibrated (bisection on common random
   numbers) so the overall conversion rate hits the configured target.

Run:
    python src/generate_data.py            # defaults: 10,000 closed / 1,200 open
    python src/generate_data.py --closed 5000 --open 600
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CLOSED = ROOT / "data" / "leads.csv"
DEFAULT_OPEN = ROOT / "data" / "open_leads.csv"

# ---------------------------------------------------------------------------
# Population definitions: share of leads, logit effect on quality, cost per lead
# ---------------------------------------------------------------------------
SOURCES = {
    # channel          share  quality logit   cost per lead (USD)
    "Website":         {"share": 0.20, "logit":  0.25, "cost":  40},
    "Google Ads":      {"share": 0.15, "logit":  0.00, "cost": 150},
    "LinkedIn Ads":    {"share": 0.12, "logit": -0.10, "cost": 170},
    "Email Campaign":  {"share": 0.15, "logit":  0.15, "cost":  45},
    "Webinar":         {"share": 0.08, "logit":  0.75, "cost":  95},
    "Trade Show":      {"share": 0.06, "logit":  0.55, "cost": 380},
    "Referral":        {"share": 0.10, "logit":  1.05, "cost":  65},
    "Cold Call":       {"share": 0.14, "logit": -0.85, "cost": 240},
}
INDUSTRIES = {
    "Technology":    {"share": 0.20, "logit":  0.20},
    "Finance":       {"share": 0.15, "logit":  0.15},
    "Healthcare":    {"share": 0.12, "logit":  0.10},
    "Manufacturing": {"share": 0.12, "logit":  0.00},
    "Retail":        {"share": 0.12, "logit": -0.10},
    "Consulting":    {"share": 0.10, "logit":  0.05},
    "Education":     {"share": 0.10, "logit": -0.05},
    "Other":         {"share": 0.09, "logit": -0.05},
}
COMPANY_SIZES = {
    "1-10":     {"share": 0.15, "logit": -0.20},
    "11-50":    {"share": 0.20, "logit": -0.05},
    "51-200":   {"share": 0.22, "logit":  0.05},
    "201-500":  {"share": 0.17, "logit":  0.10},
    "501-1000": {"share": 0.13, "logit":  0.20},
    "1000+":    {"share": 0.13, "logit":  0.30},
}
SENIORITIES = {
    "Entry":    {"share": 0.22, "logit": -0.40},
    "Mid":      {"share": 0.33, "logit":  0.00},
    "Senior":   {"share": 0.25, "logit":  0.20},
    "Director": {"share": 0.13, "logit":  0.45},
    "C-Level":  {"share": 0.07, "logit":  0.60},
}
REGIONS = {
    "North America":        {"share": 0.38, "logit":  0.10},
    "Europe":               {"share": 0.27, "logit":  0.05},
    "Asia Pacific":         {"share": 0.18, "logit":  0.00},
    "Latin America":        {"share": 0.10, "logit": -0.10},
    "Middle East & Africa": {"share": 0.07, "logit": -0.15},
}

START_DATE, END_DATE = "2025-01-01", "2026-11-30"   # 23 months of history
TARGET_CONVERSION = 0.22                             # overall lead -> won rate


def logistic(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _sample_column(rng: np.random.Generator, spec: dict, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Sample a categorical column; return (values, logit effects)."""
    keys = list(spec.keys())
    shares = np.array([spec[k]["share"] for k in keys], dtype=float)
    shares /= shares.sum()
    idx = rng.choice(len(keys), size=n, p=shares)
    effects = np.array([spec[k]["logit"] for k in keys])
    return np.array(keys)[idx], effects[idx]


def _sample_dates(rng: np.random.Generator, n: int, start: str, end: str,
                  growth: float = 0.55) -> np.ndarray:
    """Uniform-ish daily dates with a mild month-over-month growth trend."""
    days = pd.date_range(start, end, freq="D")
    t = np.linspace(0.0, 1.0, len(days))
    w = 1.0 + growth * t                       # later months get more leads
    p = np.repeat(w / w.sum(), 1)
    pick = rng.choice(len(days), size=n, p=p)
    return days[pick].strftime("%Y-%m-%d").astype(object)


def _generate_features(rng: np.random.Generator, n: int,
                       dates_start: str = START_DATE, dates_end: str = END_DATE) -> dict:
    """Generate all scoring-time features for n leads."""
    source, src_logit = _sample_column(rng, SOURCES, n)
    industry, ind_logit = _sample_column(rng, INDUSTRIES, n)
    size, size_logit = _sample_column(rng, COMPANY_SIZES, n)
    seniority, sen_logit = _sample_column(rng, SENIORITIES, n)
    region, reg_logit = _sample_column(rng, REGIONS, n)

    # Latent interest: drives every engagement counter.
    intent = rng.gamma(1.8, 1.0, n)

    visits = rng.poisson(2 + 5 * intent).astype(int)
    emails = rng.poisson(1.5 + 3.5 * intent).astype(int)
    pages = rng.poisson(3 + 10 * intent).astype(int)
    time_on_site = np.clip(rng.gamma(2.0, 0.5 + 0.8 * intent), 0.2, 180).round(1)

    warm_channel = np.isin(source, ["Referral", "Trade Show", "Webinar"])
    whitepaper = rng.binomial(1, logistic(-2.6 + 1.1 * intent))
    webinar = rng.binomial(1, logistic(-3.2 + 1.0 * intent + 1.8 * (source == "Webinar")
                                       + 0.5 * (source == "Trade Show")))
    discovery_call = rng.binomial(1, logistic(-3.2 + 1.2 * intent + 0.4 * warm_channel))
    demo = rng.binomial(1, logistic(-3.6 + 1.3 * intent + 0.3 * (source == "Website")))
    verified = rng.binomial(1, logistic(1.0 + 0.35 * intent))

    # Cost per lead: channel base price with lognormal noise.
    base_cost = np.array([SOURCES[s]["cost"] for s in source])
    cost = (base_cost * rng.lognormal(0.0, 0.30, n)).round(2)

    # Quality logit: channel + firmographics + engagement behaviour.
    # Includes interactions trees can exploit (a realistic edge for boosting):
    #   - demos matter most for enterprise accounts
    #   - a verified email only helps genuinely engaged inbound leads
    #   - unengaged cold calls almost never convert
    enterprise = np.isin(size, ["501-1000", "1000+"])
    logit = (
        src_logit + ind_logit + size_logit + sen_logit + reg_logit
        + 0.30 * np.log1p(visits)
        + 0.35 * np.log1p(emails)
        + 0.18 * np.log1p(pages)
        + 0.10 * np.log1p(time_on_site)
        + 0.45 * whitepaper + 0.60 * webinar
        + 1.05 * discovery_call + 1.25 * demo
        + 0.35 * verified
        + 0.35 * ((source == "Referral") & np.isin(seniority, ["Director", "C-Level"]))
        + 0.55 * (demo & enterprise)
        + 0.30 * (verified & (visits >= 8))
        - 0.45 * ((source == "Cold Call") & (emails < 2))
    )

    dates = _sample_dates(rng, n, dates_start, dates_end)

    return {
        "created_date": dates,
        "lead_source": source,
        "industry": industry,
        "company_size": size,
        "job_seniority": seniority,
        "region": region,
        "monthly_website_visits": visits,
        "emails_opened": emails,
        "pages_viewed": pages,
        "time_on_site_minutes": time_on_site,
        "downloaded_whitepaper": whitepaper,
        "attended_webinar": webinar,
        "had_discovery_call": discovery_call,
        "requested_demo": demo,
        "email_verified": verified,
        "marketing_cost_usd": cost,
        "_logit": logit,          # internal quality signal (never exported)
        "_intent": intent,        # internal, for cycle modelling
    }


def _funnel_z(logit: np.ndarray) -> np.ndarray:
    """Standardized quality signal: robust to the scale of the raw logit."""
    return (logit - logit.mean()) / logit.std()


def _funnel_status(rng: np.random.Generator, logit: np.ndarray) -> tuple:
    """MQL -> SQL funnel stages on the standardized quality signal.
    Roughly 55% of leads become MQL, and ~55% of MQLs are accepted as SQL."""
    z = _funnel_z(logit)
    mql = rng.binomial(1, logistic(1.0 * z + 0.2))
    sql_p = np.where(mql == 1, logistic(1.0 * z + 0.2), 0.0)
    sql = rng.binomial(1, sql_p)
    return mql, sql, z


def _generate_funnel(rng: np.random.Generator, logit: np.ndarray,
                     target_rate: float = TARGET_CONVERSION) -> dict:
    """Nested funnel MQL -> SQL -> won, auto-calibrated to the target win rate.

    The "won" stage is nested inside SQL; common random numbers plus
    bisection on the intercept guarantee the overall conversion rate."""
    mql, sql, z = _funnel_status(rng, logit)

    u_won = rng.random(len(z))
    lo, hi = -20.0, 20.0
    for _ in range(60):
        c = (lo + hi) / 2
        won = ((sql == 1) & (u_won < logistic(1.1 * z + c))).astype(int)
        if won.mean() > target_rate:
            hi = c
        else:
            lo = c
    won_p = np.where(sql == 1, logistic(1.1 * z + c), 0.0)

    return {"mql": mql, "sql": sql, "won": won, "won_p": won_p}


def _generate_cycle(rng: np.random.Generator, source: np.ndarray, won_p: np.ndarray,
                    won: np.ndarray) -> np.ndarray:
    """Sales-cycle length: won deals close faster when quality is high."""
    warm = np.isin(source, ["Referral", "Trade Show", "Webinar"]).astype(float)
    won_days = np.clip(rng.normal(56 - 10 * warm - 18 * (won_p - 0.5), 12), 7, 160)
    lost_days = np.clip(rng.normal(66 + 8 * (1 - won_p), 15), 10, 180)
    return np.where(won == 1, won_days, lost_days).round().astype(int)


def generate_closed(n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    f = _generate_features(rng, n)
    funnel = _generate_funnel(rng, f["_logit"])
    cycle = _generate_cycle(rng, f["lead_source"], funnel["won_p"], funnel["won"])

    df = pd.DataFrame(f).drop(columns=["_logit", "_intent"])
    df.insert(0, "lead_id", [f"LD-{i:06d}" for i in range(1, n + 1)])
    df["mql_qualified"] = funnel["mql"]
    df["sql_qualified"] = funnel["sql"]
    df["converted"] = funnel["won"]
    df["sales_cycle_days"] = cycle

    cols = ["lead_id", "created_date", "lead_source", "industry", "company_size",
            "job_seniority", "region", "monthly_website_visits", "emails_opened",
            "pages_viewed", "time_on_site_minutes", "downloaded_whitepaper",
            "attended_webinar", "had_discovery_call", "requested_demo",
            "email_verified", "mql_qualified", "sql_qualified",
            "sales_cycle_days", "marketing_cost_usd", "converted"]
    return df[cols]


def generate_open(n: int, seed: int) -> pd.DataFrame:
    """Open pipeline: same feature process, dates in the recent quarter,
    only the CURRENT funnel status is known - no outcome columns."""
    rng = np.random.default_rng(seed)
    f = _generate_features(rng, n, dates_start="2026-09-01", dates_end="2026-11-30")

    mql, sql, _ = _funnel_status(rng, f["_logit"])

    df = pd.DataFrame(f).drop(columns=["_logit", "_intent"])
    df.insert(0, "lead_id", [f"OP-{i:05d}" for i in range(1, n + 1)])
    df["mql_qualified"] = mql
    df["sql_qualified"] = sql
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate synthetic B2B lead data")
    ap.add_argument("--closed", type=int, default=10_000, help="closed leads (training)")
    ap.add_argument("--open", type=int, default=1_200, help="open pipeline leads")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-closed", type=Path, default=DEFAULT_CLOSED)
    ap.add_argument("--out-open", type=Path, default=DEFAULT_OPEN)
    args = ap.parse_args()

    closed = generate_closed(args.closed, args.seed)
    open_df = generate_open(args.open, args.seed + 1)

    args.out_closed.parent.mkdir(parents=True, exist_ok=True)
    closed.to_csv(args.out_closed, index=False)
    open_df.to_csv(args.out_open, index=False)

    rate = closed["converted"].mean()
    print(f"Closed leads : {len(closed):,} -> {args.out_closed}")
    print(f"  conversion rate      : {rate:.1%}")
    print(f"  MQL / SQL rate       : {closed['mql_qualified'].mean():.1%} / "
          f"{closed['sql_qualified'].mean():.1%}")
    print(f"  avg sales cycle (won): {closed.loc[closed.converted == 1, 'sales_cycle_days'].mean():.0f} days")
    print(f"  blended CAC          : ${closed['marketing_cost_usd'].sum() / closed['converted'].sum():,.0f}")
    print(f"Open pipeline : {len(open_df):,} -> {args.out_open}")


if __name__ == "__main__":
    main()
