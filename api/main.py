"""
FastAPI scoring service for the Lead Scoring project.

Endpoints:
    GET  /health        liveness probe
    GET  /model-info    model card (best model, metrics, feature contract)
    POST /score         score one lead -> probability, 0-100 score, tier
    POST /score-batch   score up to 1,000 leads, ranked by score desc

Run:
    uvicorn api.main:app --reload --port 8000
    # or: python api/main.py
"""
from __future__ import annotations

import json
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import features as F  # noqa: E402  (shared feature contract)

MODEL_PATH = ROOT / "models" / "best_model.joblib"
METADATA_PATH = ROOT / "models" / "metadata.json"

MODEL = None
METADATA: dict = {}
CATEGORY_LEVELS: dict[str, list[str]] = {}   # allowed values per categorical


# --------------------------------------------------------------------- models
class LeadFeatures(BaseModel):
    """Fields available at scoring time (leakage-safe contract)."""
    lead_source: str = Field(..., examples=["Referral"])
    industry: str = Field(..., examples=["Technology"])
    company_size: str = Field(..., examples="201-500")
    job_seniority: str = Field(..., examples=["Director"])
    region: str = Field(..., examples=["North America"])
    monthly_website_visits: int = Field(0, ge=0)
    emails_opened: int = Field(0, ge=0)
    pages_viewed: int = Field(0, ge=0)
    time_on_site_minutes: float = Field(0.0, ge=0)
    downloaded_whitepaper: int = Field(0, ge=0, le=1)
    attended_webinar: int = Field(0, ge=0, le=1)
    had_discovery_call: int = Field(0, ge=0, le=1)
    requested_demo: int = Field(0, ge=0, le=1)
    email_verified: int = Field(0, ge=0, le=1)


class ScoreResponse(BaseModel):
    lead_score: float = Field(..., ge=0, le=100, description="0-100 prioritization score")
    conversion_probability: float
    priority_tier: Literal["Hot", "Warm", "Cool"]
    model: str


class BatchResponse(BaseModel):
    count: int
    hot: int
    warm: int
    cool: int
    expected_conversions: float
    leads: list[ScoreResponse]


# ------------------------------------------------------------------ lifecycle
@asynccontextmanager
async def lifespan(app: FastAPI):
    global MODEL, METADATA, CATEGORY_LEVELS
    if not MODEL_PATH.exists():
        raise RuntimeError(
            f"Model artifact not found at {MODEL_PATH}. Run `python src/train.py` first."
        )
    MODEL = joblib.load(MODEL_PATH)
    METADATA = json.loads(METADATA_PATH.read_text())
    ohe = MODEL.named_steps["preprocessor"].named_transformers_["cat"]
    CATEGORY_LEVELS = {
        feat: list(levels)
        for feat, levels in zip(F.CATEGORICAL_FEATURES, ohe.categories_)
    }
    print(f"Loaded {METADATA['best_model']} (test ROC-AUC "
          f"{METADATA['models'][METADATA['best_model']]['roc_auc']})")
    yield


app = FastAPI(
    title="Lead Scoring API",
    description="Estimate lead-conversion probability and prioritize sales follow-up.",
    version="1.0.0",
    lifespan=lifespan,
)
app.add_middleware(CORSMiddleware, allow_origins=["*"],
                   allow_methods=["*"], allow_headers=["*"])


# -------------------------------------------------------------------- helpers
def _validate_categories(lead: LeadFeatures) -> None:
    """Reject unknown categorical values with the allowed levels (422)."""
    payload = lead.model_dump()
    bad = []
    for feat, allowed in CATEGORY_LEVELS.items():
        if payload[feat] not in allowed:
            bad.append(f"{feat}={payload[feat]!r} (allowed: {', '.join(allowed)})")
    if bad:
        raise HTTPException(status_code=422, detail=f"Unknown category value(s): {'; '.join(bad)}")


def _score(lead: LeadFeatures) -> ScoreResponse:
    X = pd.DataFrame([lead.model_dump()])[F.FEATURE_COLUMNS]
    proba = float(MODEL.predict_proba(X)[:, 1][0])
    return ScoreResponse(
        lead_score=round(100 * proba, 1),
        conversion_probability=round(proba, 4),
        priority_tier=str(F.assign_tiers(np.array([proba]))[0]),
        model=METADATA["best_model"],
    )


# ------------------------------------------------------------------- endpoints
@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_loaded": MODEL is not None}


@app.get("/model-info")
def model_info() -> dict:
    return METADATA


@app.post("/score", response_model=ScoreResponse)
def score(lead: LeadFeatures) -> ScoreResponse:
    """Score a single lead."""
    _validate_categories(lead)
    return _score(lead)


@app.post("/score-batch", response_model=BatchResponse)
def score_batch(leads: list[LeadFeatures]) -> BatchResponse:
    """Score a batch of leads (max 1,000); results ranked by score desc."""
    if not 1 <= len(leads) <= 1000:
        raise HTTPException(status_code=422, detail="Provide between 1 and 1,000 leads.")
    for lead in leads:
        _validate_categories(lead)
    X = pd.DataFrame([l.model_dump() for l in leads])[F.FEATURE_COLUMNS]
    proba = MODEL.predict_proba(X)[:, 1]
    tiers = F.assign_tiers(proba)
    results = [
        ScoreResponse(
            lead_score=round(100 * p, 1),
            conversion_probability=round(float(p), 4),
            priority_tier=str(t),
            model=METADATA["best_model"],
        )
        for p, t in zip(proba, tiers)
    ]
    results.sort(key=lambda r: r.lead_score, reverse=True)
    return BatchResponse(
        count=len(results),
        hot=sum(r.priority_tier == "Hot" for r in results),
        warm=sum(r.priority_tier == "Warm" for r in results),
        cool=sum(r.priority_tier == "Cool" for r in results),
        expected_conversions=round(float(proba.sum()), 1),
        leads=results,
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=False)
