"""Model evaluation, curve generation, bootstrap CIs, threshold & slice analysis."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def compute_classification_metrics(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute a complete set of binary classification metrics."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_prob_arr = np.clip(np.asarray(y_prob, dtype=float), 1e-6, 1 - 1e-6)
    y_pred = (y_prob_arr >= threshold).astype(int)

    cm = confusion_matrix(y_true_arr, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(x) for x in cm.ravel())

    report = classification_report(
        y_true_arr,
        y_pred,
        target_names=["Retained (0)", "Churned (1)"],
        output_dict=True,
        zero_division=0,
    )

    return {
        "threshold": round(float(threshold), 3),
        "accuracy": round(float(accuracy_score(y_true_arr, y_pred)), 4),
        "precision": round(float(precision_score(y_true_arr, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true_arr, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true_arr, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true_arr, y_prob_arr)), 4),
        "pr_auc": round(float(average_precision_score(y_true_arr, y_prob_arr)), 4),
        "brier_score": round(float(brier_score_loss(y_true_arr, y_prob_arr)), 4),
        "log_loss": round(float(log_loss(y_true_arr, y_prob_arr)), 4),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "classification_report": report,
    }


def compute_curves(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray,
    max_points: int = 200,
) -> dict[str, Any]:
    """Compute ROC, Precision-Recall, and calibration curve coordinates (downsampled for JSON)."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_prob_arr = np.asarray(y_prob, dtype=float)

    fpr, tpr, _ = roc_curve(y_true_arr, y_prob_arr)
    prec, rec, _ = precision_recall_curve(y_true_arr, y_prob_arr)

    def _downsample(arr: np.ndarray, n: int) -> list[float]:
        if len(arr) <= n:
            return [round(float(v), 5) for v in arr]
        idx = np.linspace(0, len(arr) - 1, n).astype(int)
        return [round(float(arr[i]), 5) for i in idx]

    prob_true, prob_pred = calibration_curve(y_true_arr, y_prob_arr, n_bins=10, strategy="uniform")

    return {
        "roc": {"fpr": _downsample(fpr, max_points), "tpr": _downsample(tpr, max_points)},
        "pr": {"recall": _downsample(rec, max_points), "precision": _downsample(prec, max_points)},
        "calibration": {
            "mean_predicted_prob": [round(float(v), 4) for v in prob_pred],
            "fraction_of_positives": [round(float(v), 4) for v in prob_true],
        },
    }


def compute_bootstrap_confidence_intervals(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray,
    n_bootstrap: int = 500,
    seed: int = 42,
    threshold: float = 0.5,
) -> dict[str, dict[str, float]]:
    """Estimate 95% bootstrap confidence intervals for ROC-AUC, PR-AUC, F1, Recall."""
    rng = np.random.default_rng(seed)
    y_true_arr = np.asarray(y_true, dtype=int)
    y_prob_arr = np.asarray(y_prob, dtype=float)
    n = len(y_true_arr)

    roc_scores, pr_scores, f1_scores, rec_scores = [], [], [], []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        yt = y_true_arr[idx]
        yp = y_prob_arr[idx]
        if len(np.unique(yt)) < 2:
            continue
        yhat = (yp >= threshold).astype(int)
        roc_scores.append(roc_auc_score(yt, yp))
        pr_scores.append(average_precision_score(yt, yp))
        f1_scores.append(f1_score(yt, yhat, zero_division=0))
        rec_scores.append(recall_score(yt, yhat, zero_division=0))

    def _ci(vals: list[float]) -> dict[str, float]:
        if not vals:
            return {"lower": 0.0, "upper": 0.0, "mean": 0.0}
        return {
            "mean": round(float(np.mean(vals)), 4),
            "lower": round(float(np.percentile(vals, 2.5)), 4),
            "upper": round(float(np.percentile(vals, 97.5)), 4),
        }

    return {
        "roc_auc": _ci(roc_scores),
        "pr_auc": _ci(pr_scores),
        "f1": _ci(f1_scores),
        "recall": _ci(rec_scores),
    }


def compute_threshold_analysis(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray,
    steps: int = 19,
) -> list[dict[str, Any]]:
    """Evaluate precision, recall, F1, and flagged rate across probability thresholds."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_prob_arr = np.asarray(y_prob, dtype=float)
    thresholds = np.linspace(0.10, 0.90, steps)
    rows: list[dict[str, Any]] = []
    for th in thresholds:
        y_pred = (y_prob_arr >= th).astype(int)
        rows.append(
            {
                "threshold": round(float(th), 2),
                "precision": round(float(precision_score(y_true_arr, y_pred, zero_division=0)), 4),
                "recall": round(float(recall_score(y_true_arr, y_pred, zero_division=0)), 4),
                "f1": round(float(f1_score(y_true_arr, y_pred, zero_division=0)), 4),
                "flagged_pct": round(float(y_pred.mean() * 100), 2),
                "tp": int(((y_pred == 1) & (y_true_arr == 1)).sum()),
                "fp": int(((y_pred == 1) & (y_true_arr == 0)).sum()),
                "fn": int(((y_pred == 0) & (y_true_arr == 1)).sum()),
            }
        )
    return rows


def find_optimal_f1_threshold(threshold_rows: list[dict[str, Any]]) -> float:
    """Return the threshold maximizing F1-score from threshold analysis rows."""
    if not threshold_rows:
        return 0.5
    best = max(threshold_rows, key=lambda r: (r["f1"], r["recall"]))
    return float(best["threshold"])


def compute_slice_metrics(
    X_test: pd.DataFrame,
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray,
    slice_columns: list[str] | None = None,
    threshold: float = 0.5,
) -> list[dict[str, Any]]:
    """Slice-based error analysis across key customer subpopulations."""
    cols = slice_columns or ["Contract", "InternetService", "PaymentMethod"]
    df = X_test.reset_index(drop=True).copy()
    df["_y_true"] = np.asarray(y_true, dtype=int)
    df["_y_prob"] = np.asarray(y_prob, dtype=float)
    df["_y_pred"] = (df["_y_prob"] >= threshold).astype(int)

    # Add tenure slice
    df["TenureGroup"] = pd.cut(
        pd.to_numeric(df["tenure"], errors="coerce").fillna(0),
        bins=[-1, 12, 24, 48, 72],
        labels=["0-12m", "13-24m", "25-48m", "49-72m"],
    ).astype(str)
    all_cols = [c for c in cols if c in df.columns] + ["TenureGroup"]

    results: list[dict[str, Any]] = []
    for col in all_cols:
        for group_val, grp in df.groupby(col, observed=False):
            if len(grp) < 15:
                continue
            yt = grp["_y_true"].values
            yp = grp["_y_prob"].values
            yhat = grp["_y_pred"].values
            roc = float(roc_auc_score(yt, yp)) if len(np.unique(yt)) == 2 else None
            results.append(
                {
                    "dimension": col,
                    "segment": str(group_val),
                    "count": int(len(grp)),
                    "actual_churn_rate_pct": round(float(yt.mean() * 100), 1),
                    "recall": round(float(recall_score(yt, yhat, zero_division=0)), 3),
                    "precision": round(float(precision_score(yt, yhat, zero_division=0)), 3),
                    "f1": round(float(f1_score(yt, yhat, zero_division=0)), 3),
                    "roc_auc": round(roc, 3) if roc is not None else None,
                }
            )
    return results
