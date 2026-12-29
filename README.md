# AI-Based Lead Scoring & Sales Conversion Prediction

Predictive analytics project that estimates lead-conversion probability and ranks the
sales pipeline so teams work the right leads first. Built around the four KPIs the
business runs on — **conversion rate**, **customer acquisition cost (CAC)**,
**sales-cycle duration**, and **qualified leads (MQL/SQL)** — and shipped as three
production-style components: a **FastAPI** scoring service, a **Streamlit** executive
dashboard, and a **SQLite** analytical warehouse driven by plain **SQL**.

| | |
|---|---|
| Models compared | Logistic Regression vs Random Forest vs LightGBM (5-fold CV + hold-out) |
| Selected model | Logistic Regression — test ROC-AUC **0.851**, PR-AUC **0.616** |
| Prioritization lift | Top decile converts at **70.5%** vs 22.0% baseline (**3.2x**) |
| Business value | Contacting the **top 20%** of scored leads captures **54.8%** of all won deals (2.7x random) |
| Dataset | 10,000 closed leads + 1,200 open pipeline (synthetic, fully reproducible, seed=42) |

![Executive overview](docs/dashboard_overview.png)
![Model insights](docs/dashboard_model.png)
![Lead prioritization](docs/dashboard_prioritization.png)

## Architecture

```
                    generate_data.py
                          |
                   data/leads.csv, open_leads.csv
                          |
                  sql/schema.sql (SQLite DDL)
                          |
                    data/leads.db  <-- sql/queries.sql (named KPI queries)
                     |                          |
              src/train.py                src/database.py
        (LR / RF / LightGBM,               (KPI engine used by
         CV, hold-out test,                 the dashboard)
         model selection)
                     |
        models/best_model.joblib + metadata.json
          |                        |
   api/main.py              app/dashboard.py
   (FastAPI scoring)        (Streamlit analytics:
                             Overview / EDA / Model
                             Insights / Prioritization /
                             What-If)
```

## Project structure

```
lead-scoring-project/
├── api/main.py               FastAPI service: /score, /score-batch, /model-info
├── app/dashboard.py          Streamlit dashboard (5 pages)
├── sql/schema.sql            SQLite DDL + indexes
├── sql/queries.sql           Named KPI queries (single source of truth)
├── src/generate_data.py      Reproducible synthetic lead generator
├── src/database.py           CSV -> SQLite loader + query runner
├── src/features.py           Feature contract (leakage-safe) shared by all components
├── src/train.py              Model comparison, selection, artifacts, gains analysis
├── data/                     leads.csv, open_leads.csv, leads.db (generated)
├── models/                   best_model.joblib, metadata.json (model card)
├── outputs/                  comparison + curves + gains tables + PNG charts
└── docs/                     dashboard screenshots
```

## Quickstart

Requires Python 3.10+.

```bash
pip install -r requirements.txt

make all          # generate data -> build SQLite warehouse -> train + compare models
make app          # Streamlit dashboard -> http://localhost:8501
make api          # FastAPI service  -> http://localhost:8000/docs
```

Or step by step:

```bash
python src/generate_data.py          # 10,000 closed + 1,200 open leads (seed 42)
python src/database.py --rebuild     # build data/leads.db, print SQL KPI overview
python src/train.py                 # train, compare, select, save artifacts
streamlit run app/dashboard.py      # dashboard
uvicorn api.main:app --port 8000     # scoring API (interactive docs at /docs)
```

## The data

Synthetic but realistic B2B pipeline data with genuine, learnable structure:

- **Channels** — 8 sources with different quality and cost (Referral converts 32.7% at
  $209 CAC; Cold Call converts 12.9% at $1,912 CAC).
- **Firmographics** — industry, company size, contact seniority, region.
- **Engagement** — website visits, email opens, page views, time on site, whitepaper
  download, webinar attendance, discovery call, demo request, verified email.
- **Funnel** — nested MQL -> SQL -> Won stages (54% / 33% / 22% of leads).
- **Economics** — per-lead marketing cost by channel, sales-cycle length
  (won deals close ~49 days vs ~74 for lost), 22% overall conversion.

Every number in the dashboard comes from this dataset, so all KPIs reconcile.

## Methodology notes

- **Leakage-safe features.** Only information available at scoring time is used. CRM
  funnel stages (MQL/SQL), sales-cycle length and marketing cost are excluded from the
  model and used for KPI analytics only. The contract lives in `src/features.py` and is
  enforced by the API's Pydantic schema.
- **Honest model selection.** The three models are statistically close (AUC 0.841-0.851).
  The interpretable logistic baseline edges out the ensembles — the signal in B2B
  funnels is largely monotone, and trees over-fit the funnel noise. Selection is by
  hold-out ROC-AUC; swapping the production model is a one-line change.
- **Prioritization value, not just accuracy.** The gains/lift analysis on the hold-out
  set is what the business buys: with the same sales capacity, working the ranked list
  captures 54.8% of wins in the top 20% of leads instead of 20% at random.
- **Reproducible.** Fixed seeds end to end; regenerating data, warehouse, and models
  yields identical artifacts.

## API examples

```bash
# Score one lead
curl -X POST localhost:8000/score -H "Content-Type: application/json" -d '{
  "lead_source": "Referral", "industry": "Technology", "company_size": "1000+",
  "job_seniority": "Director", "region": "North America",
  "monthly_website_visits": 15, "emails_opened": 12, "pages_viewed": 30,
  "time_on_site_minutes": 9.5, "downloaded_whitepaper": 1, "attended_webinar": 1,
  "had_discovery_call": 1, "requested_demo": 1, "email_verified": 1
}'
# -> {"lead_score": 91.4, "conversion_probability": 0.9136, "priority_tier": "Hot", ...}

# Batch scoring (ranked), model card, liveness
curl -X POST localhost:8000/score-batch -H "Content-Type: application/json" -d '[ {...}, {...} ]'
curl localhost:8000/model-info
curl localhost:8000/health
```

Unknown category values are rejected with a 422 listing the allowed levels.

## Dashboard pages

| Page | What it answers |
|---|---|
| Executive Overview | KPI cards (conversion, CAC, cycle, MQL/SQL), funnel, monthly trend, channel scorecard — straight from the named SQL queries |
| Lead Analytics | Conversion by source/seniority/size, engagement won-vs-lost, cycle distribution, funnel quality by channel — with interactive sidebar filters |
| Model Insights | Model comparison, ROC/PR curves, signed conversion drivers, cumulative gains + decile lift table |
| Lead Prioritization | The 1,200 open leads ranked by score into Hot/Warm/Cool tiers, expected wins, CRM-ready CSV download |
| What-If Scoring | Score a described lead: probability, tier, percentile vs history |

## Tech stack

Python - pandas / NumPy - scikit-learn - LightGBM - SQLite (SQL KPI engine) -
FastAPI + Pydantic - Streamlit + Plotly - joblib
