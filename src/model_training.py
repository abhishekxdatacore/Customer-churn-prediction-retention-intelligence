"""End-to-end leak-free model training, hyperparameter tuning, and persistence."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

import config
from src.data_loader import load_raw_dataset, validate_dataset
from src.evaluation import (
    compute_bootstrap_confidence_intervals,
    compute_classification_metrics,
    compute_curves,
    compute_slice_metrics,
    compute_threshold_analysis,
    find_optimal_f1_threshold,
)
from src.explainability import compute_global_shap_summary, save_shap_summary
from src.preprocessing import build_preprocessor, clean_raw_dataframe, split_train_test


def _build_model_specs(scale_pos_weight_balanced: float) -> list[dict[str, Any]]:
    """Define candidate estimators and hyperparameter search spaces."""
    return [
        {
            "name": "Logistic Regression",
            "scale_numeric": True,
            "estimator": LogisticRegression(max_iter=2000, random_state=config.RANDOM_STATE),
            "param_distributions": {
                "model__C": [0.01, 0.05, 0.1, 0.3, 1.0, 3.0, 10.0],
                "model__class_weight": [None, "balanced"],
                "model__solver": ["lbfgs", "liblinear"],
            },
            "n_iter": 12,
        },
        {
            "name": "Decision Tree",
            "scale_numeric": False,
            "estimator": DecisionTreeClassifier(random_state=config.RANDOM_STATE),
            "param_distributions": {
                "model__max_depth": [3, 4, 5, 6, 8, 10],
                "model__min_samples_split": [10, 20, 40, 60],
                "model__min_samples_leaf": [5, 10, 20, 30],
                "model__class_weight": [None, "balanced"],
                "model__criterion": ["gini", "entropy"],
            },
            "n_iter": 14,
        },
        {
            "name": "Random Forest",
            "scale_numeric": False,
            "estimator": RandomForestClassifier(
                random_state=config.RANDOM_STATE,
                n_jobs=1,
            ),
            "param_distributions": {
                "model__n_estimators": [120, 200, 300],
                "model__max_depth": [6, 8, 10, 14, None],
                "model__min_samples_split": [5, 10, 20],
                "model__min_samples_leaf": [2, 5, 10],
                "model__max_features": ["sqrt", "log2"],
                "model__class_weight": [None, "balanced", "balanced_subsample"],
            },
            "n_iter": 14,
        },
        {
            "name": "Gradient Boosting",
            "scale_numeric": False,
            "estimator": GradientBoostingClassifier(random_state=config.RANDOM_STATE),
            "param_distributions": {
                "model__n_estimators": [100, 150, 220],
                "model__learning_rate": [0.02, 0.04, 0.06, 0.1],
                "model__max_depth": [2, 3, 4],
                "model__min_samples_leaf": [10, 20, 35],
                "model__subsample": [0.75, 0.85, 1.0],
            },
            "n_iter": 12,
        },
        {
            "name": "XGBoost",
            "scale_numeric": False,
            "estimator": XGBClassifier(
                random_state=config.RANDOM_STATE,
                eval_metric="logloss",
                n_jobs=1,
                tree_method="hist",
            ),
            "param_distributions": {
                "model__n_estimators": [120, 200, 260],
                "model__learning_rate": [0.02, 0.04, 0.06, 0.1],
                "model__max_depth": [2, 3, 4, 5],
                "model__min_child_weight": [2, 5, 10],
                "model__subsample": [0.75, 0.85, 0.95],
                "model__colsample_bytree": [0.65, 0.8, 0.95],
                "model__reg_alpha": [0.0, 0.1, 0.5, 1.0],
                "model__reg_lambda": [1.0, 2.0, 5.0],
                "model__scale_pos_weight": [1.0, round(scale_pos_weight_balanced * 0.65, 2), round(scale_pos_weight_balanced, 2)],
            },
            "n_iter": 16,
        },
    ]


def _composite_selection_score(cv_roc: float, cv_pr: float, cv_f1: float) -> float:
    """Weighted business validation score emphasizing ranking + churn F1 over accuracy."""
    return 0.45 * cv_roc + 0.35 * cv_pr + 0.20 * cv_f1


def _strip_param_prefix(params: dict[str, Any]) -> dict[str, Any]:
    """Convert `model__C` keys to readable JSON-safe dict."""
    cleaned: dict[str, Any] = {}
    for k, v in params.items():
        key = k.replace("model__", "")
        if isinstance(v, (np.integer,)):
            cleaned[key] = int(v)
        elif isinstance(v, (np.floating,)):
            cleaned[key] = float(v)
        else:
            cleaned[key] = v
    return cleaned


def train_and_evaluate_all_models(
    dataset_path: Path | None = None,
    save_to_db: bool = True,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run the full ML lifecycle: load, validate, split, tune, evaluate, explain, persist."""
    t_start = time.time()
    path = dataset_path or config.DEFAULT_DATASET_PATH

    if verbose:
        print(f"[1/6] Loading and validating dataset from: {path}")
    raw_df = load_raw_dataset(path)
    validation = validate_dataset(raw_df, require_target=True, require_id=True)
    if not validation["is_valid"]:
        raise ValueError(f"Dataset validation failed: {validation['errors']}")

    # Save cleaned display CSV for EDA/BI (no ML fitting involved)
    cleaned_display_df, clean_summary = clean_raw_dataframe(
        raw_df, drop_duplicates=True, impute_total_charges_for_display=True
    )
    config.PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    cleaned_display_df.to_csv(config.PROCESSED_DATASET_PATH, index=False)

    # Clean dataframe for ML WITHOUT imputing TotalCharges (pipeline imputes inside CV folds)
    cleaned_ml_df, _ = clean_raw_dataframe(
        raw_df, drop_duplicates=True, impute_total_charges_for_display=False
    )

    if verbose:
        print(
            f"[2/6] Stratified {int((1-config.TEST_SIZE)*100)}/{int(config.TEST_SIZE*100)} "
            f"split on {len(cleaned_ml_df):,} records..."
        )
    X_train, X_test, y_train, y_test = split_train_test(cleaned_ml_df)

    pos_count = int(y_train.sum())
    neg_count = int(len(y_train) - pos_count)
    scale_pos_weight = neg_count / max(pos_count, 1)

    cv = StratifiedKFold(
        n_splits=config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE
    )
    scoring = {
        "roc_auc": "roc_auc",
        "pr_auc": "average_precision",
        "f1": "f1",
        "recall": "recall",
        "precision": "precision",
        "accuracy": "accuracy",
    }

    trained_pipelines: dict[str, Pipeline] = {}
    model_results: dict[str, Any] = {}

    # Naive Baseline (majority class) for rigorous comparison
    if verbose:
        print("[3/6] Evaluating naive baseline (majority class)...")
    baseline_pipe = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(scale_numeric=True)),
            ("model", DummyClassifier(strategy="most_frequent")),
        ]
    )
    baseline_pipe.fit(X_train, y_train)
    baseline_prob = baseline_pipe.predict_proba(X_test)[:, 1]
    baseline_test_metrics = compute_classification_metrics(y_test, baseline_prob, threshold=0.5)
    baseline_entry = {
        "name": "Naive Baseline (Majority)",
        "is_baseline": True,
        "best_params": {"strategy": "most_frequent"},
        "train_time_sec": 0.0,
        "cv_metrics": {
            "roc_auc": 0.5,
            "roc_auc_std": 0.0,
            "pr_auc": round(float(y_train.mean()), 4),
            "pr_auc_std": 0.0,
            "f1": 0.0,
            "f1_std": 0.0,
            "recall": 0.0,
            "precision": 0.0,
            "accuracy": round(float(1.0 - y_train.mean()), 4),
            "selection_score": _composite_selection_score(0.5, float(y_train.mean()), 0.0),
        },
        "test_metrics": baseline_test_metrics,
        "curves": compute_curves(y_test, baseline_prob),
    }

    # Tune and evaluate candidate models strictly on X_train
    model_specs = _build_model_specs(scale_pos_weight)
    best_name = ""
    best_selection_score = -1.0

    for spec in model_specs:
        name = spec["name"]
        if verbose:
            print(f"[4/6] Tuning {name} ({config.CV_FOLDS}-fold stratified CV)...")
        m_start = time.time()

        pipe = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(scale_numeric=spec["scale_numeric"])),
                ("model", spec["estimator"]),
            ]
        )

        search = RandomizedSearchCV(
            estimator=pipe,
            param_distributions=spec["param_distributions"],
            n_iter=spec["n_iter"],
            scoring="roc_auc",
            cv=cv,
            n_jobs=1,
            random_state=config.RANDOM_STATE,
            refit=True,
            error_score="raise",
        )
        search.fit(X_train, y_train)
        best_pipe: Pipeline = search.best_estimator_

        # Multi-metric stratified CV evaluation on the tuned pipeline config
        cv_scores = cross_validate(
            best_pipe, X_train, y_train, cv=cv, scoring=scoring, n_jobs=1
        )
        cv_roc = float(cv_scores["test_roc_auc"].mean())
        cv_pr = float(cv_scores["test_pr_auc"].mean())
        cv_f1 = float(cv_scores["test_f1"].mean())
        cv_rec = float(cv_scores["test_recall"].mean())
        cv_prec = float(cv_scores["test_precision"].mean())
        cv_acc = float(cv_scores["test_accuracy"].mean())
        sel_score = _composite_selection_score(cv_roc, cv_pr, cv_f1)

        # Untouched hold-out test evaluation
        y_test_prob = best_pipe.predict_proba(X_test)[:, 1]
        test_metrics_default = compute_classification_metrics(y_test, y_test_prob, threshold=0.5)
        threshold_rows = compute_threshold_analysis(y_test, y_test_prob)
        opt_threshold = find_optimal_f1_threshold(threshold_rows)
        test_metrics_optimal = compute_classification_metrics(
            y_test, y_test_prob, threshold=opt_threshold
        )
        curves = compute_curves(y_test, y_test_prob)
        boot_ci = compute_bootstrap_confidence_intervals(
            y_test, y_test_prob, n_bootstrap=400, seed=config.RANDOM_STATE, threshold=0.5
        )
        elapsed = round(time.time() - m_start, 2)

        trained_pipelines[name] = best_pipe
        model_results[name] = {
            "name": name,
            "is_baseline": False,
            "best_params": _strip_param_prefix(search.best_params_),
            "train_time_sec": elapsed,
            "cv_metrics": {
                "roc_auc": round(cv_roc, 4),
                "roc_auc_std": round(float(cv_scores["test_roc_auc"].std()), 4),
                "pr_auc": round(cv_pr, 4),
                "pr_auc_std": round(float(cv_scores["test_pr_auc"].std()), 4),
                "f1": round(cv_f1, 4),
                "f1_std": round(float(cv_scores["test_f1"].std()), 4),
                "recall": round(cv_rec, 4),
                "precision": round(cv_prec, 4),
                "accuracy": round(cv_acc, 4),
                "selection_score": round(sel_score, 4),
            },
            "test_metrics": test_metrics_default,
            "optimal_threshold": opt_threshold,
            "test_metrics_optimal": test_metrics_optimal,
            "bootstrap_ci_95": boot_ci,
            "threshold_analysis": threshold_rows,
            "curves": curves,
        }

        if verbose:
            print(
                f"      -> CV ROC-AUC={cv_roc:.4f} | CV PR-AUC={cv_pr:.4f} | "
                f"CV F1={cv_f1:.4f} | Test ROC-AUC={test_metrics_default['roc_auc']:.4f} | "
                f"Test Recall={test_metrics_default['recall']:.4f} ({elapsed}s)"
            )

        if sel_score > best_selection_score:
            best_selection_score = sel_score
            best_name = name

    best_pipeline = trained_pipelines[best_name]
    best_prob = best_pipeline.predict_proba(X_test)[:, 1]
    slice_metrics = compute_slice_metrics(
        X_test, y_test, best_prob, threshold=0.5
    )

    if verbose:
        print(f"[5/6] Best model selected: {best_name} (Composite CV Score={best_selection_score:.4f})")
        print("      Computing global SHAP explainability...")

    shap_summary = compute_global_shap_summary(best_pipeline, X_test, max_samples=350)
    save_shap_summary(shap_summary)

    # Save compact SHAP background matrix (from training data) for single-record explanations
    bg_sample = X_train.sample(n=min(120, len(X_train)), random_state=config.RANDOM_STATE)
    bg_transformed = best_pipeline.named_steps["preprocessor"].transform(bg_sample)
    joblib.dump(bg_transformed, config.SHAP_BACKGROUND_PATH)

    # Persist trained artifacts
    trained_at = datetime.now(timezone.utc).isoformat()
    joblib.dump(best_pipeline, config.MODEL_ARTIFACT_PATH)
    joblib.dump(trained_pipelines, config.ALL_MODELS_PATH)

    metadata: dict[str, Any] = {
        "model_version": config.MODEL_VERSION,
        "best_model_name": best_name,
        "trained_at_utc": trained_at,
        "training_duration_sec": round(time.time() - t_start, 2),
        "dataset_path": str(path),
        "total_records": int(len(cleaned_ml_df)),
        "train_records": int(len(X_train)),
        "test_records": int(len(X_test)),
        "positive_class_rate_train": round(float(y_train.mean()), 4),
        "positive_class_rate_test": round(float(y_test.mean()), 4),
        "scale_pos_weight_ratio": round(float(scale_pos_weight), 4),
        "cv_folds": config.CV_FOLDS,
        "random_state": config.RANDOM_STATE,
        "selection_criterion": "Composite CV score: 0.45 * ROC-AUC + 0.35 * PR-AUC + 0.20 * F1",
        "best_params": model_results[best_name]["best_params"],
        "best_test_metrics": model_results[best_name]["test_metrics"],
        "best_optimal_threshold": model_results[best_name]["optimal_threshold"],
        "cleaning_summary": clean_summary,
        "input_features": config.REQUIRED_INPUT_COLUMNS,
        "artifact_size_kb": round(config.MODEL_ARTIFACT_PATH.stat().st_size / 1024, 1),
    }

    evaluation_payload: dict[str, Any] = {
        "metadata": metadata,
        "baseline": baseline_entry,
        "models": model_results,
        "best_model_slice_analysis": slice_metrics,
        "data_validation": {
            "row_count": validation["row_count"],
            "column_count": validation["column_count"],
            "coercion_issues": validation["coercion_issues"],
            "duplicate_rows": validation["duplicate_rows"],
            "warnings": validation["warnings"],
        },
    }

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(config.MODEL_METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    with open(config.EVALUATION_RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(evaluation_payload, f, indent=2)

    if save_to_db:
        if verbose:
            print("[6/6] Storing model metadata, metrics, and customer records in SQLite...")
        try:
            from database.db import init_db, log_training_run, seed_customers_if_empty

            init_db()
            log_training_run(metadata, model_results, best_name)
            seed_customers_if_empty(cleaned_display_df)
        except Exception as exc:
            print(f"[WARNING] Database logging skipped due to error: {exc}")

    if verbose:
        print(f"Done in {metadata['training_duration_sec']}s! Artifacts saved to {config.MODELS_DIR}")

    return evaluation_payload


if __name__ == "__main__":
    train_and_evaluate_all_models(verbose=True)
