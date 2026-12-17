"""Load the trained model and turn inputs into a burnout risk report."""

from __future__ import annotations

import bisect
import json
import os

import joblib
import numpy as np
import pandas as pd

from .features import (DAILY_TIME_HOURS, GENDERS, LIKERT_FEATURES, OCCUPATIONS, PLATFORMS,
                       RELATIONSHIPS, TARGET_ITEMS, build_features, build_target, features_from_form,
                       score_to_band)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Behaviour inputs a person can change; used for the "what drives my score" view
ADJUSTABLE = {
    "daily_sm_hours": "Daily social media time",
    **{k: v[1] for k, v in LIKERT_FEATURES.items()},
}


class BurnoutPredictor:
    def __init__(self, model_dir: str = os.path.join(ROOT, "models")):
        self.model = joblib.load(os.path.join(model_dir, "burnout_model.joblib"))
        with open(os.path.join(model_dir, "model_card.json")) as f:
            self.card = json.load(f)
        self.population = self.card["population_scores"]
        self.medians = self.card["train_medians"]
        self.interval = self.card["error_interval_80"]
        self.cuts = tuple(self.card.get("decision_cutoffs", (40.0, 70.0)))

    # ------------------------------------------------------------ validation
    @staticmethod
    def validate_form(d: dict) -> list[str]:
        errors = []
        try:
            age = float(d.get("age"))
            if not 10 <= age <= 100:
                errors.append("Age must be between 10 and 100.")
        except (TypeError, ValueError):
            errors.append("Age must be a number.")
        if d.get("daily_time") not in DAILY_TIME_HOURS:
            errors.append("Choose your average daily social media time.")
        for name, (_col, label) in LIKERT_FEATURES.items():
            try:
                v = int(d.get(name))
                if not 1 <= v <= 5:
                    raise ValueError
            except (TypeError, ValueError):
                errors.append(f"'{label}' must be a whole number from 1 to 5.")
        if d.get("gender") not in GENDERS:
            errors.append(f"Gender must be one of {GENDERS}.")
        if d.get("relationship") not in RELATIONSHIPS:
            errors.append(f"Relationship status must be one of {RELATIONSHIPS}.")
        if d.get("occupation") not in OCCUPATIONS:
            errors.append(f"Occupation must be one of {OCCUPATIONS}.")
        bad = [p for p in (d.get("platforms") or []) if p not in PLATFORMS]
        if bad:
            errors.append(f"Unknown platforms: {bad}.")
        return errors

    # ------------------------------------------------------------ prediction
    def _predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.clip(self.model.predict(X), 0, 100)

    def percentile(self, score: float) -> float:
        return 100 * bisect.bisect_left(self.population, score) / len(self.population)

    def report(self, d: dict) -> dict:
        X = features_from_form(d)
        score = float(self._predict(X)[0])

        # What-if analysis: how much would the score move if this one behaviour
        # were at the typical (median) level of survey respondents?
        drivers = []
        for feat, label in ADJUSTABLE.items():
            Xw = X.copy()
            Xw[feat] = self.medians[feat]
            delta = score - float(self._predict(Xw)[0])
            drivers.append({"feature": feat, "label": label, "value": float(X[feat].iloc[0]),
                            "typical": self.medians[feat], "effect": round(delta, 1)})
        drivers.sort(key=lambda r: -abs(r["effect"]))

        return {
            "score": round(score, 1),
            "band": score_to_band(score, self.cuts),
            "range": [round(max(0, score - self.interval), 1), round(min(100, score + self.interval), 1)],
            "percentile": round(self.percentile(score)),
            "drivers": drivers,
        }

    def predict_survey_csv(self, raw: pd.DataFrame) -> dict:
        """Score raw survey rows (original column names). If the symptom answers
        are also present, compare predictions with the actual scores."""
        X = build_features(raw)
        preds = self._predict(X)
        rows = pd.DataFrame({"predicted_score": preds.round(1),
                             "predicted_band": [score_to_band(p, self.cuts) for p in preds]})
        result = {"n": int(len(rows))}
        if all(c in raw.columns for c in TARGET_ITEMS.values()):
            actual = build_target(raw)
            ok = actual.notna().to_numpy()
            rows["actual_score"] = actual.round(1)
            rows["actual_band"] = [score_to_band(a) if pd.notna(a) else None for a in actual]
            if ok.any():
                err = np.abs(preds[ok] - actual[ok].to_numpy())
                base = np.abs(actual[ok].to_numpy() - self.card["train_target_mean"])
                result["evaluation"] = {
                    "mae": round(float(err.mean()), 2),
                    "baseline_mae": round(float(base.mean()), 2),
                    "band_accuracy": round(float((rows.loc[ok, "predicted_band"] == rows.loc[ok, "actual_band"]).mean()), 3),
                }
        result["rows"] = rows.where(rows.notna(), None).to_dict(orient="records")
        result["band_counts"] = rows["predicted_band"].value_counts().to_dict()
        return result
