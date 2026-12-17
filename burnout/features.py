"""
Shared data definitions for the Digital Burnout project.

Everything that turns a raw survey row into model inputs lives here, so the
training script, the dashboard and the batch-prediction script all process
data in exactly the same way. That is what lets the model run safely on
unseen data.

Key design rule (the fix for the original project):
    The TARGET (burnout score) is built ONLY from the wellbeing / symptom
    questions. The FEATURES are built ONLY from screen-time and usage
    behaviour plus demographics. No column is used on both sides, so the
    model has to learn a real relationship instead of re-learning a formula.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# Raw survey column names (dataset: "Social Media and Mental Health", 2022)
# --------------------------------------------------------------------------
COL_AGE = "1. What is your age?"
COL_GENDER = "2. Gender"
COL_RELATIONSHIP = "3. Relationship Status"
COL_OCCUPATION = "4. Occupation Status"
COL_USES_SM = "6. Do you use social media?"
COL_PLATFORMS = "7. What social media platforms do you commonly use?"
COL_DAILY_TIME = "8. What is the average time you spend on social media every day?"
COL_PURPOSELESS = "9. How often do you find yourself using Social media without a specific purpose?"
COL_DISTRACTED_BY_SM = "10. How often do you get distracted by Social media when you are busy doing something?"
COL_RESTLESS = "11. Do you feel restless if you haven't used Social media in a while?"
COL_COMPARE = "15. On a scale of 1-5, how often do you compare yourself to other successful people through the use of social media?"
COL_COMPARE_FEEL = "16. Following the previous question, how do you feel about these comparisons, generally speaking?"
COL_VALIDATION = "17. How often do you look to seek validation from features of social media?"

# Outcome (symptom) items -> burnout score. Cronbach's alpha = 0.80 on this data.
COL_WORRY = "13. On a scale of 1 to 5, how much are you bothered by worries?"
COL_CONCENTRATION = "14. Do you find it difficult to concentrate on things?"
COL_DEPRESSED = "18. How often do you feel depressed or down?"
COL_INTEREST = "19. On a scale of 1 to 5, how frequently does your interest in daily activities fluctuate?"
COL_SLEEP = "20. On a scale of 1 to 5, how often do you face issues regarding sleep?"

TARGET_ITEMS = {
    "worry": COL_WORRY,
    "concentration": COL_CONCENTRATION,
    "low_mood": COL_DEPRESSED,
    "interest_loss": COL_INTEREST,
    "sleep_issues": COL_SLEEP,
}

# Deliberately NOT used anywhere:
#   Q12 "how easily distracted are you" - a general cognitive trait that
#       overlaps with the concentration symptom; using it as a feature would
#       leak part of the target.
#   Q5 organisation affiliation - mostly duplicates occupation, 6% missing.
#   Q6 "do you use social media" - 478 of 481 answered Yes, so no signal.
#   Timestamp - irrelevant.

DAILY_TIME_HOURS = {
    "Less than an Hour": 0.5,
    "Between 1 and 2 hours": 1.5,
    "Between 2 and 3 hours": 2.5,
    "Between 3 and 4 hours": 3.5,
    "Between 4 and 5 hours": 4.5,
    "More than 5 hours": 5.5,
}

PLATFORMS = [
    "Facebook", "Instagram", "YouTube", "Twitter", "Discord",
    "Reddit", "Pinterest", "TikTok", "Snapchat",
]

GENDERS = ["Female", "Male", "Other"]
RELATIONSHIPS = ["Single", "In a relationship", "Married", "Divorced"]
OCCUPATIONS = ["School Student", "University Student", "Salaried Worker", "Retired"]

# Behaviour questions answered on a 1-5 scale (feature name -> raw column, label)
LIKERT_FEATURES = {
    "purposeless_use": (COL_PURPOSELESS, "Use social media without a specific purpose"),
    "distracted_by_sm": (COL_DISTRACTED_BY_SM, "Get distracted by social media while busy"),
    "restless_without_sm": (COL_RESTLESS, "Feel restless when not using social media"),
    "social_comparison": (COL_COMPARE, "Compare yourself to others on social media"),
    "comparison_feeling": (COL_COMPARE_FEEL, "How you feel about those comparisons (1 = bad, 5 = good)"),
    "validation_seeking": (COL_VALIDATION, "Seek validation (likes, comments) on social media"),
}

NUMERIC_FEATURES = ["age", "daily_sm_hours", "num_platforms", *LIKERT_FEATURES.keys()]
BINARY_FEATURES = [*[f"uses_{p.lower()}" for p in PLATFORMS]]
CATEGORICAL_FEATURES = ["gender", "relationship", "occupation"]
FEATURE_COLUMNS = NUMERIC_FEATURES + BINARY_FEATURES + CATEGORICAL_FEATURES

# Risk bands are cut on the OUTCOME scale (0-100), which maps back to the
# average answer on the five 1-5 symptom questions:
#   Low      < 40  -> average answer below 2.6  (symptoms rarely / sometimes)
#   Moderate 40-70 -> average answer 2.6 - 3.8
#   High     >= 70 -> average answer 3.8 or more (symptoms often / very often)
BANDS = [(0, 40, "Low"), (40, 70, "Moderate"), (70, 101, "High")]


BAND_NAMES = [b[2] for b in BANDS]
DEFAULT_CUTS = (40.0, 70.0)


def score_to_band(score: float, cuts: tuple[float, float] = DEFAULT_CUTS) -> str:
    """Map a score to Low / Moderate / High.

    For TRUE scores always use the default cuts (40 / 70). For PREDICTED
    scores the app uses tuned decision cut-offs (see train.py), because a
    regression model pulls its predictions toward the middle of the scale.
    """
    low, high = cuts
    if score < low:
        return "Low"
    if score < high:
        return "Moderate"
    return "High"


def _clean_gender(value) -> str:
    v = str(value).strip().lower()
    if v == "female":
        return "Female"
    if v == "male":
        return "Male"
    return "Other"


def _clip_likert(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").clip(1, 5)


def build_target(raw: pd.DataFrame) -> pd.Series:
    """Burnout score 0-100 = mean of the five symptom items, rescaled from 1-5."""
    items = raw[list(TARGET_ITEMS.values())].apply(_clip_likert)
    return ((items.mean(axis=1) - 1) / 4 * 100).rename("burnout_score")


def build_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Turn raw survey rows (original column names) into model features.

    Works on any number of rows and tolerates unseen categories / missing
    values: those are passed on as NaN or 'Other' and handled by the model
    pipeline's imputers and encoders.
    """
    out = pd.DataFrame(index=raw.index)
    out["age"] = pd.to_numeric(raw.get(COL_AGE), errors="coerce")
    out["daily_sm_hours"] = raw.get(COL_DAILY_TIME).map(DAILY_TIME_HOURS)

    platforms = raw.get(COL_PLATFORMS, pd.Series("", index=raw.index)).fillna("").astype(str)
    platform_sets = platforms.apply(lambda s: {p.strip().lower() for p in s.split(",") if p.strip()})
    out["num_platforms"] = platform_sets.apply(len)
    for p in PLATFORMS:
        out[f"uses_{p.lower()}"] = platform_sets.apply(lambda s, p=p: int(p.lower() in s))

    for name, (col, _label) in LIKERT_FEATURES.items():
        out[name] = _clip_likert(raw.get(col))

    out["gender"] = raw.get(COL_GENDER).apply(_clean_gender)
    out["relationship"] = raw.get(COL_RELATIONSHIP).astype(str).str.strip()
    out["occupation"] = raw.get(COL_OCCUPATION).astype(str).str.strip()
    return out[FEATURE_COLUMNS]


def features_from_form(d: dict) -> pd.DataFrame:
    """Build one feature row from the dashboard's simple JSON payload."""
    platforms = d.get("platforms") or []
    if isinstance(platforms, str):
        platforms = [p for p in platforms.split(",") if p.strip()]
    raw = {
        COL_AGE: d.get("age"),
        COL_GENDER: d.get("gender", "Other"),
        COL_RELATIONSHIP: d.get("relationship", "Single"),
        COL_OCCUPATION: d.get("occupation", "University Student"),
        COL_PLATFORMS: ", ".join(platforms),
        COL_DAILY_TIME: d.get("daily_time"),
    }
    for name, (col, _label) in LIKERT_FEATURES.items():
        raw[col] = d.get(name)
    return build_features(pd.DataFrame([raw]))


def load_dataset(path: str) -> tuple[pd.DataFrame, pd.Series]:
    raw = pd.read_csv(path)
    X = build_features(raw)
    y = build_target(raw)
    keep = y.notna()
    return X[keep].reset_index(drop=True), y[keep].reset_index(drop=True)
