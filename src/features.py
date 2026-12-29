"""
Feature contract shared by training, the FastAPI service and the dashboard.

Only information available at scoring time may enter the model:

  categorical : lead_source, industry, company_size, job_seniority, region
  numeric     : website visits, email opens, page views, time on site,
                whitepaper / webinar / discovery call / demo flags, email verified

Deliberately excluded (outcome or post-hoc CRM data -> target leakage):
  lead_id, created_date, mql_qualified, sql_qualified,
  sales_cycle_days, marketing_cost_usd, converted
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

CATEGORICAL_FEATURES = ["lead_source", "industry", "company_size", "job_seniority", "region"]

NUMERIC_FEATURES = [
    "monthly_website_visits",
    "emails_opened",
    "pages_viewed",
    "time_on_site_minutes",
    "downloaded_whitepaper",
    "attended_webinar",
    "had_discovery_call",
    "requested_demo",
    "email_verified",
]

FEATURE_COLUMNS = CATEGORICAL_FEATURES + NUMERIC_FEATURES
TARGET = "converted"

HOT_THRESHOLD = 0.70       # probability >= 0.70 -> "Hot"
WARM_THRESHOLD = 0.40      # probability >= 0.40 -> "Warm", else "Cool"
TIER_ORDER = ["Hot", "Warm", "Cool"]


def build_preprocessor(scale_numeric: bool = False) -> ColumnTransformer:
    """One-hot encode categoricals; optionally scale numerics (for LR)."""
    num = StandardScaler() if scale_numeric else "passthrough"
    return ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
            ("num", num, NUMERIC_FEATURES),
        ],
        verbose_feature_names_out=False,
    )


def assign_tiers(probabilities: np.ndarray) -> np.ndarray:
    """Map conversion probabilities to sales-actionable priority tiers."""
    return np.select(
        [probabilities >= HOT_THRESHOLD, probabilities >= WARM_THRESHOLD],
        ["Hot", "Warm"],
        default="Cool",
    )


def score_frame(model, df: pd.DataFrame) -> pd.DataFrame:
    """Score a lead dataframe: probability, 0-100 lead score, priority tier."""
    X = df[FEATURE_COLUMNS]
    proba = model.predict_proba(X)[:, 1]
    out = df.copy()
    out["conversion_probability"] = proba.round(4)
    out["lead_score"] = (100 * proba).round(1)
    out["priority_tier"] = assign_tiers(proba)
    return out
