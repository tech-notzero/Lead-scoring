#!/usr/bin/env python3
"""
Train and compare lead-conversion models, select the best, persist artifacts.

Models (all wrapped in a preprocessing pipeline):
  - Logistic Regression (scaled numerics, interpretable baseline)
  - Random Forest
  - LightGBM

Outputs:
  models/best_model.joblib         best pipeline, ready for the API/dashboard
  models/metadata.json             model card: metrics, features, thresholds
  outputs/model_comparison.csv     CV + test metrics for all models
  outputs/feature_importance.csv   top drivers of the best model
  outputs/gains_table.csv          decile gains/lift on the hold-out test set
  outputs/*.png                    ROC, PR, importance and gains charts

Run:  python src/train.py
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent))
import database
import features as F

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
OUTPUTS_DIR = ROOT / "outputs"
RANDOM_STATE = 42

MODELS: dict[str, dict] = {
    "Logistic Regression": {
        "estimator": lambda: LogisticRegression(max_iter=2000, C=1.0, random_state=RANDOM_STATE),
        "scale_numeric": True,
    },
    "Random Forest": {
        "estimator": lambda: RandomForestClassifier(
            n_estimators=400, min_samples_leaf=5, n_jobs=-1, random_state=RANDOM_STATE
        ),
        "scale_numeric": False,
    },
    "LightGBM": {
        "estimator": lambda: lgb.LGBMClassifier(
            n_estimators=400, learning_rate=0.03, num_leaves=15,
            min_child_samples=50, subsample=0.85, colsample_bytree=0.85,
            reg_lambda=1.0, n_jobs=-1,
            random_state=RANDOM_STATE, verbose=-1,
        ),
        "scale_numeric": False,
    },
}


def make_pipeline(spec: dict):
    from sklearn.pipeline import Pipeline
    return Pipeline([
        ("preprocessor", F.build_preprocessor(scale_numeric=spec["scale_numeric"])),
        ("model", spec["estimator"]()),
    ])


def evaluate(name: str, y_true: np.ndarray, proba: np.ndarray) -> dict:
    pred = (proba >= 0.5).astype(int)
    tp = int(((pred == 1) & (y_true == 1)).sum())
    fp = int(((pred == 1) & (y_true == 0)).sum())
    fn = int(((pred == 0) & (y_true == 1)).sum())
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    return {
        "model": name,
        "roc_auc": round(roc_auc_score(y_true, proba), 4),
        "pr_auc": round(average_precision_score(y_true, proba), 4),
        "brier": round(brier_score_loss(y_true, proba), 4),
        "log_loss": round(log_loss(y_true, proba, labels=[0, 1]), 4),
        "accuracy": round((pred == y_true).mean(), 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(2 * precision * recall / max(precision + recall, 1e-9), 4),
    }


def main() -> None:
    MODELS_DIR.mkdir(exist_ok=True)
    OUTPUTS_DIR.mkdir(exist_ok=True)

    leads = database.load_leads()
    X = leads[F.FEATURE_COLUMNS]
    y = leads[F.TARGET].values
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    print(f"Loaded {len(leads):,} leads "
          f"(train {len(X_train):,} / test {len(X_test):,}, "
          f"positive rate {y.mean():.1%})\n")

    # ------------------------------------------------------------- train all
    results, fitted, test_proba = [], {}, {}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    for name, spec in MODELS.items():
        pipe = make_pipeline(spec)
        cv_auc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
        pipe.fit(X_train, y_train)
        proba = pipe.predict_proba(X_test)[:, 1]
        metrics = evaluate(name, y_test, proba)
        metrics["cv_auc_mean"] = round(cv_auc.mean(), 4)
        metrics["cv_auc_std"] = round(cv_auc.std(), 4)
        results.append(metrics)
        fitted[name], test_proba[name] = pipe, proba
        print(f"{name:<20} CV AUC {cv_auc.mean():.4f} +- {cv_auc.std():.4f} | "
              f"test AUC {metrics['roc_auc']:.4f} | PR AUC {metrics['pr_auc']:.4f}")

    comparison = pd.DataFrame(results).set_index("model")
    comparison.to_csv(OUTPUTS_DIR / "model_comparison.csv")

    # ------------------------------------------------------------ pick best
    best_name = comparison["roc_auc"].idxmax()
    best = fitted[best_name]
    joblib.dump(best, MODELS_DIR / "best_model.joblib")
    print(f"\nBest model by test ROC-AUC: {best_name} -> models/best_model.joblib")

    # ---------------------------------------------------- feature importance
    names = best.named_steps["preprocessor"].get_feature_names_out()
    estimator = best.named_steps["model"]
    if hasattr(estimator, "feature_importances_"):
        imp = estimator.feature_importances_.astype(float)
        signed = np.full_like(imp, np.nan)          # tree importances are unsigned
    else:  # logistic regression: keep signed standardized coefficients
        imp = np.abs(estimator.coef_[0])
        signed = estimator.coef_[0]
    importance = (
        pd.DataFrame({"feature": names, "importance": imp, "coefficient": signed})
        .assign(importance=lambda d: d.importance / d.importance.sum())
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
    importance.to_csv(OUTPUTS_DIR / "feature_importance.csv", index=False)

    # ------------------------------------------------------- gains / lift
    proba = test_proba[best_name]
    order = np.argsort(-proba)
    gains = pd.DataFrame({
        "y_true": y_test[order], "y_score": proba[order],
        "lead_rank": np.arange(1, len(y_test) + 1),
    })
    gains["decile"] = pd.qcut(gains.lead_rank, 10, labels=[f"D{i}" for i in range(1, 11)])
    gains["top_fraction"] = gains.lead_rank / len(gains)
    gains["cumulative_leads_pct"] = 100 * gains.top_fraction
    total_won = gains.y_true.sum()
    gains["cumulative_won"] = gains.y_true.cumsum()
    gains["cumulative_capture_pct"] = 100 * gains.cumulative_won / total_won

    table = gains.groupby("decile", observed=True).agg(
        leads=("y_true", "size"),
        won=("y_true", "sum"),
        avg_score=("y_score", "mean"),
        conversion_rate=("y_true", "mean"),
        capture_pct=("cumulative_capture_pct", "last"),
        leads_pct=("cumulative_leads_pct", "last"),
    ).reset_index()
    baseline = y_test.mean()
    table["lift"] = (table.conversion_rate / baseline).round(2)
    table["conversion_rate"] = (100 * table.conversion_rate).round(1)
    table["capture_pct"] = table.capture_pct.round(1)
    table["avg_score"] = (100 * table.avg_score).round(1)
    table.to_csv(OUTPUTS_DIR / "gains_table.csv", index=False)

    top20_capture = float(gains.loc[gains.top_fraction <= 0.20, "cumulative_capture_pct"].iloc[-1])
    top_decile_conv = float(table.loc[table.decile == "D1", "conversion_rate"].iloc[0])
    business_value = {
        "baseline_conversion_pct": round(100 * baseline, 2),
        "top_decile_conversion_pct": top_decile_conv,
        "top20_capture_pct": round(top20_capture, 1),
        "lift_top20": round(top20_capture / 20, 2),
    }
    print(f"Business value (hold-out test): {business_value}")

    # ------------------------------------------------------------- model card
    import sklearn
    metadata = {
        "best_model": best_name,
        "selected_by": "test ROC-AUC",
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset": {
            "source": "data/leads.csv -> SQLite data/leads.db",
            "n_train": int(len(X_train)), "n_test": int(len(X_test)),
            "positive_rate": round(float(y.mean()), 4),
        },
        "models": {r["model"]: {k: v for k, v in r.items() if k != "model"} for r in results},
        "business_value": business_value,
        "features": {
            "categorical": F.CATEGORICAL_FEATURES,
            "numeric": F.NUMERIC_FEATURES,
            "excluded_for_leakage": ["mql_qualified", "sql_qualified",
                                     "sales_cycle_days", "marketing_cost_usd"],
        },
        "thresholds": {"hot": F.HOT_THRESHOLD, "warm": F.WARM_THRESHOLD},
        "versions": {"python": sys.version.split()[0], "scikit_learn": sklearn.__version__,
                     "lightgbm": lgb.__version__, "pandas": pd.__version__},
    }
    (MODELS_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2))

    # ---------------------------------------------------------------- charts
    _save_curves(y_test, test_proba, OUTPUTS_DIR)
    _chart_roc(y_test, test_proba, OUTPUTS_DIR / "roc_curves.png")
    _chart_pr(y_test, test_proba, OUTPUTS_DIR / "pr_curves.png")
    _chart_importance(importance.head(15), OUTPUTS_DIR / "feature_importance.png")
    _chart_gains(gains, top20_capture, OUTPUTS_DIR / "gains_chart.png")
    print(f"Artifacts written to {MODELS_DIR} and {OUTPUTS_DIR}")


def _save_curves(y_test: np.ndarray, probas: dict, out: Path) -> None:
    """Persist ROC / PR curve points as tidy CSVs for the dashboard."""
    roc, pr = [], []
    for name, p in probas.items():
        fpr, tpr, _ = roc_curve(y_test, p)
        roc.append(pd.DataFrame({"model": name, "fpr": fpr, "tpr": tpr}))
        prec, rec, _ = precision_recall_curve(y_test, p)
        pr.append(pd.DataFrame({"model": name, "precision": prec, "recall": rec}))
    pd.concat(roc).to_csv(out / "roc_curves.csv", index=False)
    pd.concat(pr).to_csv(out / "pr_curves.csv", index=False)


# --------------------------------------------------------------------- charts
def _chart_roc(y_test, probas, path: Path) -> None:
    plt.figure(figsize=(6.5, 5))
    for name, p in probas.items():
        fpr, tpr, _ = roc_curve(y_test, p)
        plt.plot(fpr, tpr, lw=2, label=f"{name} (AUC {roc_auc_score(y_test, p):.3f})")
    plt.plot([0, 1], [0, 1], "k--", lw=1, label="Random")
    plt.xlabel("False positive rate")
    plt.ylabel("True positive rate")
    plt.title("ROC curves - hold-out test set")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def _chart_pr(y_test, probas, path: Path) -> None:
    plt.figure(figsize=(6.5, 5))
    for name, p in probas.items():
        pr, rc, _ = precision_recall_curve(y_test, p)
        plt.plot(rc, pr, lw=2,
                 label=f"{name} (AP {average_precision_score(y_test, p):.3f})")
    plt.axhline(y_test.mean(), color="k", ls="--", lw=1,
                label=f"Baseline ({y_test.mean():.0%})")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-recall curves - hold-out test set")
    plt.legend(loc="upper right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def _chart_importance(top: pd.DataFrame, path: Path) -> None:
    signed = top["coefficient"].notna().any()
    top = top.assign(direction=np.where(top["coefficient"].fillna(1) >= 0,
                                        "raises conversion", "lowers conversion")
                     if signed else "importance")
    colors = {"raises conversion": "#2E8B57", "lowers conversion": "#C0392B",
              "importance": "#0F4C81"}
    plt.figure(figsize=(7, 5.5))
    ax = plt.gca()
    for direction, grp in top.groupby("direction"):
        ax.barh(grp.feature, grp.importance, color=colors[direction],
                label=direction if signed else None)
    ax.invert_yaxis()
    plt.xlabel("Relative importance")
    plt.title("Top drivers of conversion (best model)")
    if signed:
        plt.legend(loc="lower right")
    plt.grid(alpha=0.3, axis="x")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def _chart_gains(gains: pd.DataFrame, top20_capture: float, path: Path) -> None:
    plt.figure(figsize=(6.5, 5))
    plt.plot(gains.cumulative_leads_pct, gains.cumulative_capture_pct,
             lw=2, color="#0F4C81", label="Model")
    plt.plot([0, 100], [0, 100], "k--", lw=1, label="Random contact order")
    plt.scatter([20], [top20_capture], color="#C0392B", zorder=5,
                label=f"Top 20% of leads capture {top20_capture:.0f}% of wins")
    plt.xlabel("% of leads contacted (ranked by score)")
    plt.ylabel("% of won deals captured")
    plt.title("Cumulative gains - lead prioritization value")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
