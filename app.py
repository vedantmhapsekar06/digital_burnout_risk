"""
Digital Burnout Risk dashboard.

Run:  python app.py   then open http://localhost:5000
"""

import io

import pandas as pd
from flask import Flask, jsonify, render_template, request

from burnout.features import (DAILY_TIME_HOURS, GENDERS, LIKERT_FEATURES, OCCUPATIONS, PLATFORMS,
                              RELATIONSHIPS)
from burnout.predictor import BurnoutPredictor

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024  # 5 MB upload limit
predictor = BurnoutPredictor()


@app.route("/")
def dashboard():
    return render_template(
        "index.html",
        card=predictor.card,
        daily_times=list(DAILY_TIME_HOURS),
        likert=[{"name": k, "label": v[1]} for k, v in LIKERT_FEATURES.items()],
        platforms=PLATFORMS, genders=GENDERS, relationships=RELATIONSHIPS, occupations=OCCUPATIONS,
    )


@app.route("/health")
def health():
    return jsonify({"status": "ok", "model": predictor.card["chosen_model"]})


@app.route("/api/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True) or {}
    errors = predictor.validate_form(data)
    if errors:
        return jsonify({"errors": errors}), 400
    return jsonify(predictor.report(data))


@app.route("/api/predict_csv", methods=["POST"])
def predict_csv():
    file = request.files.get("file")
    if not file:
        return jsonify({"errors": ["Upload a CSV file."]}), 400
    try:
        raw = pd.read_csv(io.BytesIO(file.read()))
    except Exception as exc:  # noqa: BLE001 - report any parse problem to the user
        return jsonify({"errors": [f"Could not read CSV: {exc}"]}), 400
    from burnout.features import COL_DAILY_TIME
    if COL_DAILY_TIME not in raw.columns:
        return jsonify({"errors": ["CSV must use the survey's column names "
                                   "(see data/holdout_unseen.csv for an example)."]}), 400
    return jsonify(predictor.predict_survey_csv(raw))


if __name__ == "__main__":
    app.run(debug=False, port=5000)
