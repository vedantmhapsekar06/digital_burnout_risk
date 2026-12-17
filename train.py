"""
Train and evaluate the Digital Burnout Risk model.

Pipeline
  1. Load the survey, build features (usage behaviour) and the target
     (burnout symptom score) from separate questions - see burnout/features.py.
  2. Hold out 20% of people as a test set that is never touched until the end.
  3. On the training 80% only: tune several models with repeated 5-fold
     cross-validation. Imputation, scaling and encoding live INSIDE the
     pipeline, so every CV fold is preprocessed using its own training part.
  4. Pick a model with the one-standard-error rule (the simplest model whose
     CV error is within one standard error of the best) to avoid overfitting.
  5. Evaluate once on the held-out test set, compare against a baseline that
     always predicts the average, and save the model, metrics and plots.

Run:  python train.py
"""

from __future__ import annotations

import json
import os

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import (GridSearchCV, KFold, RepeatedKFold, cross_val_predict,
                                     learning_curve, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from burnout.features import (BAND_NAMES, BANDS, BINARY_FEATURES, DEFAULT_CUTS, CATEGORICAL_FEATURES, FEATURE_COLUMNS,
                              LIKERT_FEATURES, NUMERIC_FEATURES, load_dataset, score_to_band)

SEED = 42
DATA_PATH = "data/smmh.csv"
MODEL_DIR = "models"
PLOT_DIR = "static/plots"
HOLDOUT_PATH = "data/holdout_unseen.csv"

# Chart styling (light surface)
INK, INK2, GRID, SURFACE = "#191919", "#666666", "#e7e7e7", "#ffffff"
BLUE, ORANGE = "#257de0", "#f47230"
BAND_COLORS = {"Low": "#0aac23", "Moderate": "#fbb315", "High": "#dc3c3d"}

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.titlecolor": INK, "axes.titlesize": 13, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.axisbelow": True, "axes.spines.right": False, "font.size": 10.5,
})

FEATURE_LABELS = {
    "age": "Age",
    "daily_sm_hours": "Daily social media hours",
    "num_platforms": "Number of platforms used",
    **{k: v[1].split(" (")[0] for k, v in LIKERT_FEATURES.items()},
    "gender": "Gender", "relationship": "Relationship status", "occupation": "Occupation",
}


def make_preprocessor(scale: bool) -> ColumnTransformer:
    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    return ColumnTransformer([
        ("num", Pipeline(num_steps), NUMERIC_FEATURES),
        ("bin", SimpleImputer(strategy="most_frequent"), BINARY_FEATURES),
        ("cat", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]), CATEGORICAL_FEATURES),
    ])


# Ordered from simplest to most complex (used by the one-standard-error rule)
CANDIDATES = {
    "Baseline (always predict mean)": (
        Pipeline([("prep", make_preprocessor(False)), ("model", DummyRegressor())]), {}),
    "Ridge regression": (
        Pipeline([("prep", make_preprocessor(True)), ("model", Ridge())]),
        {"model__alpha": [1, 3, 10, 30, 100, 300, 1000]}),
    "Gradient boosting": (
        Pipeline([("prep", make_preprocessor(False)),
                  ("model", HistGradientBoostingRegressor(random_state=SEED, l2_regularization=1.0))]),
        {"model__learning_rate": [0.03, 0.1], "model__max_depth": [2, 3],
         "model__max_iter": [100, 200], "model__min_samples_leaf": [20, 40]}),
    "Random forest": (
        Pipeline([("prep", make_preprocessor(False)),
                  ("model", RandomForestRegressor(n_estimators=300, random_state=SEED, n_jobs=-1))]),
        {"model__max_depth": [4, 6, 10], "model__min_samples_leaf": [5, 10, 20],
         "model__max_features": [0.3, 0.6]}),
}


def band_metrics(y_true, y_pred, cuts=DEFAULT_CUTS) -> dict:
    """True bands always use the standard 40/70 cuts; predicted bands use `cuts`."""
    order = BAND_NAMES
    t = np.array([order.index(score_to_band(v)) for v in y_true])
    p = np.array([order.index(score_to_band(v, cuts)) for v in y_pred])
    return {"band_accuracy": float((t == p).mean()),
            "band_within_one": float((np.abs(t - p) <= 1).mean()),
            "confusion": pd.crosstab(pd.Series(t, name="true"), pd.Series(p, name="pred"))
                           .reindex(index=range(3), columns=range(3), fill_value=0).values.tolist()}


def regression_metrics(y_true, y_pred) -> dict:
    return {"mae": float(mean_absolute_error(y_true, y_pred)),
            "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
            "r2": float(r2_score(y_true, y_pred)),
            "spearman": float(spearmanr(y_true, y_pred).statistic) if np.ptp(y_pred) > 1e-9 else None}


def tune_cutoffs(model, X_train, y_train, seeds=(0, 1, 2)):
    """Choose decision cut-offs for PREDICTED scores that best recover the true
    bands, using out-of-fold predictions on the training set only.

    Regression shrinks predictions toward the mean, so the standard 40/70 cuts
    rarely fire for Low or High. Accuracy is averaged over several CV shuffles
    for stability; ties go to the cut-offs closest to 40/70.
    """
    oofs = [cross_val_predict(model, X_train, y_train, cv=KFold(5, shuffle=True, random_state=sd))
            for sd in seeds]
    true = np.array([score_to_band(v) for v in y_train])

    def acc(c):
        return np.mean([(np.array([score_to_band(v, c) for v in o]) == true).mean() for o in oofs])

    grid = [(a, b) for a in range(30, 51) for b in range(55, 76)]
    scored = [(acc(c), -abs(c[0] - 40) - abs(c[1] - 70), c) for c in grid]
    best_acc, _, best = max(scored)
    return (float(best[0]), float(best[1])), float(best_acc), float(acc(DEFAULT_CUTS))


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, name), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {PLOT_DIR}/{name}")


def main():
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(PLOT_DIR, exist_ok=True)

    # ---------------------------------------------------------------- data
    raw = pd.read_csv(DATA_PATH)
    X, y = load_dataset(DATA_PATH)
    bands = y.apply(score_to_band)
    print(f"Respondents: {len(X)}   Features: {X.shape[1]}")
    print("Burnout score: mean %.1f, sd %.1f" % (y.mean(), y.std()))
    print("Bands:", bands.value_counts().to_dict())

    idx_train, idx_test = train_test_split(
        np.arange(len(X)), test_size=0.2, random_state=SEED, stratify=bands)
    X_train, X_test = X.iloc[idx_train], X.iloc[idx_test]
    y_train, y_test = y.iloc[idx_train], y.iloc[idx_test]
    # Raw rows of the held-out people, without the symptom answers, for the
    # batch-prediction demo (predict.py). The model never sees these rows.
    raw.iloc[idx_test].to_csv(HOLDOUT_PATH, index=False)
    print(f"Train: {len(X_train)}   Test (held out): {len(X_test)}")

    # -------------------------------------------------- model selection (CV)
    cv = RepeatedKFold(n_splits=5, n_repeats=3, random_state=SEED)
    results = {}
    for name, (pipe, grid) in CANDIDATES.items():
        search = GridSearchCV(pipe, grid or {}, cv=cv, scoring="neg_mean_absolute_error",
                              return_train_score=True, n_jobs=-1)
        search.fit(X_train, y_train)
        i = search.best_index_
        cvr = search.cv_results_
        n_splits = cv.get_n_splits()
        results[name] = {
            "search": search,
            "cv_mae": float(-cvr["mean_test_score"][i]),
            "cv_mae_se": float(cvr["std_test_score"][i] / np.sqrt(n_splits)),
            "cv_mae_sd": float(cvr["std_test_score"][i]),
            "cv_train_mae": float(-cvr["mean_train_score"][i]),
            "best_params": {k.replace("model__", ""): v for k, v in search.best_params_.items()},
        }
        print(f"  {name:<32} CV MAE {results[name]['cv_mae']:5.2f} ± {results[name]['cv_mae_se']:.2f}"
              f"   (fit-set MAE {results[name]['cv_train_mae']:5.2f})  {results[name]['best_params']}")

    real = {k: v for k, v in results.items() if not k.startswith("Baseline")}
    best_name = min(real, key=lambda k: real[k]["cv_mae"])
    threshold = real[best_name]["cv_mae"] + real[best_name]["cv_mae_se"]
    chosen = next(k for k in real if real[k]["cv_mae"] <= threshold)  # simplest within 1 SE
    print(f"\nLowest CV error: {best_name}.  Chosen by one-SE rule: {chosen}")
    model = results[chosen]["search"].best_estimator_

    # ----------------------------------------------- final held-out evaluation
    # Decision cut-offs for predicted scores (training data only)
    cuts, cv_band_tuned, cv_band_default = tune_cutoffs(model, X_train, y_train)
    print(f"\nDecision cut-offs for predicted scores: {cuts[0]:.0f} / {cuts[1]:.0f}"
          f"  (CV band accuracy {cv_band_default:.1%} with 40/70 -> {cv_band_tuned:.1%})")

    pred_train = model.predict(X_train)
    pred_test = np.clip(model.predict(X_test), 0, 100)
    base_test = np.full(len(y_test), y_train.mean())
    test_m = {**regression_metrics(y_test, pred_test), **band_metrics(y_test, pred_test, cuts)}
    test_default_cuts = band_metrics(y_test, pred_test, DEFAULT_CUTS)
    train_m = regression_metrics(y_train, pred_train)
    base_m = {**regression_metrics(y_test, base_test), **band_metrics(y_test, base_test)}
    print("\nHeld-out test set:")
    print(f"  {'':<10}{'MAE':>8}{'R²':>8}{'Band acc':>10}")
    print(f"  {'Model':<10}{test_m['mae']:8.2f}{test_m['r2']:8.3f}{test_m['band_accuracy']:10.1%}")
    print(f"  {'Baseline':<10}{base_m['mae']:8.2f}{base_m['r2']:8.3f}{base_m['band_accuracy']:10.1%}")
    print(f"  Band accuracy with plain 40/70 cut-offs: {test_default_cuts['band_accuracy']:.1%}")
    print(f"  Train MAE {train_m['mae']:.2f}  vs CV MAE {results[chosen]['cv_mae']:.2f}"
          f"  vs test MAE {test_m['mae']:.2f}  (similar = not overfitting)")

    # Typical error range from out-of-fold predictions on the training set
    oof = cross_val_predict(model, X_train, y_train, cv=5)
    interval = float(np.quantile(np.abs(y_train - oof), 0.8))

    # Permutation importance on the held-out set (honest, model-agnostic)
    perm = permutation_importance(model, X_test, y_test, n_repeats=30, random_state=SEED,
                                  scoring="neg_mean_absolute_error")
    importance = (pd.DataFrame({"feature": FEATURE_COLUMNS, "mean": perm.importances_mean,
                                "sd": perm.importances_std}))
    # Group the nine platform flags into one entry for readability
    plat = importance["feature"].str.startswith("uses_")
    platforms_row = pd.DataFrame([{"feature": "platforms_used", "mean": importance.loc[plat, "mean"].sum(),
                                   "sd": float(np.sqrt((importance.loc[plat, "sd"] ** 2).sum()))}])
    importance = pd.concat([importance[~plat], platforms_row]).sort_values("mean", ascending=False)
    FEATURE_LABELS["platforms_used"] = "Which platforms (9 flags)"

    # ------------------------------------------------------------------ plots
    print("\nPlots:")
    # 1. Distribution of the burnout score with band cut-offs
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    bins = np.arange(-2.5, 105, 5)  # scores move in 5-point steps; centre bins on them
    for lo, hi, name in BANDS:
        vals = y[(y >= lo) & (y < hi)]
        ax.hist(vals, bins=bins, color=BAND_COLORS[name], edgecolor=SURFACE, linewidth=2,
                label=f"{name}: {lo}–{min(hi, 100)} ({len(vals)} people)")
    ax.set(xlabel="Burnout risk score (0–100)", ylabel="Respondents", xlim=(-3, 103))
    ax.grid(axis="x", visible=False)
    ax.set_title("How burnout scores are distributed in the survey")
    ax.legend(frameon=False, loc="upper left")
    save(fig, "score_distribution.png")

    # 2. Burnout score vs daily social-media time (data, not model)
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    order = sorted(X["daily_sm_hours"].dropna().unique())
    labels = ["<1h", "1–2h", "2–3h", "3–4h", "4–5h", ">5h"]
    means = [y[X["daily_sm_hours"] == h].mean() for h in order]
    sems = [y[X["daily_sm_hours"] == h].sem() * 1.96 for h in order]
    counts = [int((X["daily_sm_hours"] == h).sum()) for h in order]
    ax.bar(labels, means, yerr=sems, color=BLUE, width=0.6, capsize=4,
           error_kw={"ecolor": INK2, "linewidth": 1})
    for i, (m, n) in enumerate(zip(means, counts)):
        ax.text(i, 3, f"n={n}", ha="center", color=SURFACE, fontsize=9)
    ax.set(xlabel="Average daily social media time", ylabel="Mean burnout score (95% CI)", ylim=(0, 100))
    ax.grid(axis="x", visible=False)
    ax.set_title("More daily social media time goes with higher burnout scores")
    save(fig, "score_by_daily_time.png")

    # 3. Model comparison (CV on training data)
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    names = list(results)
    vals = [results[n]["cv_mae"] for n in names]
    errs = [results[n]["cv_mae_sd"] for n in names]
    colors = [ORANGE if n == chosen else ("#b0b0b0" if n.startswith("Baseline") else BLUE) for n in names]
    ax.barh(names[::-1], vals[::-1], xerr=errs[::-1], color=colors[::-1], height=0.55,
            error_kw={"ecolor": INK2, "linewidth": 1, "capsize": 3})
    for i, v in enumerate(vals[::-1]):
        ax.text(0.6, i, f"{v:.1f}", va="center", color=SURFACE, fontweight="bold")
    ax.set(xlabel="Cross-validated mean absolute error (points, lower is better)")
    ax.set_title(f"Model comparison on training data — chosen: {chosen}")
    ax.grid(axis="y", visible=False)
    save(fig, "model_comparison.png")

    # 4. Predicted vs actual on held-out test set
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ax.fill_between([0, 100], [0 - interval, 100 - interval], [0 + interval, 100 + interval],
                    color=BLUE, alpha=0.08, linewidth=0, label=f"±{interval:.0f} pts (80% of errors)")
    ax.plot([0, 100], [0, 100], color=INK2, linestyle="--", linewidth=1, label="Perfect prediction")
    ax.scatter(y_test, pred_test, s=30, color=BLUE, edgecolor=SURFACE, linewidth=1, label="Test respondent")
    ax.set(xlim=(0, 100), ylim=(0, 100), xlabel="Actual burnout score", ylabel="Predicted burnout score")
    ax.set_title(f"Unseen test data: MAE {test_m['mae']:.1f}, R² {test_m['r2']:.2f}")
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    save(fig, "predicted_vs_actual.png")

    # 5. Learning curve: training error vs validation error
    sizes, tr, va = learning_curve(model, X_train, y_train, cv=cv, train_sizes=np.linspace(0.15, 1, 7),
                                   scoring="neg_mean_absolute_error", n_jobs=-1)
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for scores, color, label in ((-tr, BLUE, "Training error"), (-va, ORANGE, "Validation error")):
        m, s = scores.mean(axis=1), scores.std(axis=1)
        ax.fill_between(sizes, m - s, m + s, color=color, alpha=0.12, linewidth=0)
        ax.plot(sizes, m, color=color, linewidth=2, marker="o", markersize=6)
        ax.text(sizes[-1] + 6, m[-1], label, color=INK, va="center", fontsize=9.5)
    ax.axhline(base_m["mae"], color="#b0b0b0", linestyle="--", linewidth=1)
    ax.text(sizes[0], base_m["mae"] - 0.45, "Baseline error (always predict the mean)", color=INK2, fontsize=9)
    ax.set(xlabel="Number of training respondents", ylabel="Mean absolute error",
           xlim=(sizes[0] - 10, sizes[-1] + 80))
    ax.set_title("Learning curve — small train/validation gap means no overfitting")
    save(fig, "learning_curve.png")

    # 6. Permutation importance
    top = importance.head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ax.barh([FEATURE_LABELS.get(f, f) for f in top["feature"]], top["mean"], xerr=top["sd"],
            color=BLUE, height=0.6, error_kw={"ecolor": INK2, "linewidth": 1, "capsize": 3})
    ax.axvline(0, color=INK2, linewidth=0.8)
    ax.set(xlabel="Increase in test error when the feature is shuffled (points)")
    ax.set_title("What the model relies on (measured on unseen test data)")
    ax.grid(axis="y", visible=False)
    save(fig, "feature_importance.png")

    # ---------------------------------------------------------------- save
    joblib.dump(model, os.path.join(MODEL_DIR, "burnout_model.joblib"))
    medians = X_train[NUMERIC_FEATURES].median().to_dict()
    card = {
        "dataset": {"name": "Social Media and Mental Health survey (2022)", "respondents": int(len(X)),
                    "train": int(len(X_train)), "test": int(len(X_test))},
        "target": {"items": ["worry", "difficulty concentrating", "feeling depressed or down",
                             "fluctuating interest in daily activities", "sleep issues"],
                   "cronbach_alpha": 0.80, "bands": BANDS},
        "chosen_model": chosen,
        "lowest_cv_error_model": best_name,
        "cv": {k: {kk: vv for kk, vv in v.items() if kk != "search"} for k, v in results.items()},
        "decision_cutoffs": list(cuts),
        "cutoff_tuning": {"cv_band_accuracy_default": cv_band_default, "cv_band_accuracy_tuned": cv_band_tuned,
                          "test_band_accuracy_default": test_default_cuts["band_accuracy"],
                          "test_confusion_default": test_default_cuts["confusion"]},
        "train": train_m, "test": test_m, "baseline_test": base_m,
        "error_interval_80": interval,
        "train_target_mean": float(y_train.mean()),
        "feature_importance": [
            {"feature": r.feature, "label": FEATURE_LABELS.get(r.feature, r.feature),
             "mean": float(r.mean), "sd": float(r.sd)} for r in importance.itertuples()],
        "train_medians": {k: float(v) for k, v in medians.items()},
        "population_scores": sorted(round(float(v), 2) for v in y),
    }
    with open(os.path.join(MODEL_DIR, "model_card.json"), "w") as f:
        json.dump(card, f, indent=2)
    print(f"\nSaved {MODEL_DIR}/burnout_model.joblib and {MODEL_DIR}/model_card.json")
    print(f"Held-out raw rows for the unseen-data demo: {HOLDOUT_PATH}")


if __name__ == "__main__":
    main()
