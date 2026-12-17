# Digital Burnout & Screen Time Analysis

Predicts a **0–100 Burnout Risk Score** from a person's social media habits, and shows it in an interactive dashboard. The model is trained on a real survey and tested on people it never saw during training.

![Dashboard](docs/dashboard.png)

---

## Why this version is different

The first version of this project was circular. It **made up** a burnout label as a weighted sum of screen-time columns (`0.35·screen + 0.30·social + …`), then trained Random Forest and XGBoost to predict that label **from the same columns**. The high accuracy only showed that a model can relearn a formula; it said nothing about burnout. The data was also synthetic and contradictory: for example, app time was often larger than total screen time.

This version fixes that:

| | Old version | This version |
|---|---|---|
| Data | Synthetic, internally inconsistent | Real survey: 481 respondents, 2022 |
| Target | Formula built from the input columns (leakage) | **Separately measured** symptoms: worry, poor concentration, low mood, loss of interest, sleep problems |
| Inputs | Same columns as the target | Social media habits plus demographics only; no overlap with the target |
| Preprocessing | Scaler fit on all data before the split | Done inside the pipeline, fit on training folds only |
| Model choice | Arbitrary hyperparameters | Repeated 5-fold CV on training data, one-standard-error rule |
| Evaluation | Accuracy on a leaked label | Held-out test set, compared with a baseline, overfitting check |

---

## Data

`data/smmh.csv` holds the *Social Media and Mental Health* survey (481 respondents, collected April–May 2022, published on Kaggle and mirrored on GitHub). Each person answered:

- **Habits (model inputs):** daily social media time, platforms used, and how often they use it without purpose, get distracted by it, feel restless without it, compare themselves to others, how those comparisons feel, and how often they seek validation. Also age, gender, relationship status and occupation.
- **Symptoms (target):** five questions on a 1–5 scale: bothered by worries, difficulty concentrating, feeling depressed or down, fluctuating interest in daily activities, and sleep problems.

**Burnout Risk Score** = average of the five symptom answers, rescaled from 1–5 to 0–100. The five items form a reliable scale (Cronbach's α = 0.80).

| Band | Score | Meaning |
|---|---|---|
| 🟢 Low | 0–39 | Symptoms rarely or sometimes |
| 🟡 Moderate | 40–69 | Symptoms sometimes to often |
| 🔴 High | 70–100 | Symptoms often or very often |

The bands are cut on the **symptom** scale, not on the inputs.

**Decision cut-offs for predictions: 45 and 62.** A regression model pulls its predictions toward the middle, so with the plain 40/70 limits it rarely predicts Low or High. `train.py` therefore tunes the limits applied to *predicted* scores, using out-of-fold predictions on the training data only. True scores still use 40/70.

Deliberately excluded: Q12 ("how easily distracted are you") overlaps with the concentration symptom and would leak target information. Q5 (organisation) duplicates occupation. Q6 ("do you use social media") is "Yes" for 478 of 481 people, so it carries no information.

---

## Results (on 97 held-out people)

| | Model (Ridge regression) | Baseline: always predict the average |
|---|---|---|
| Mean absolute error | **15.6 points** | 21.2 points |
| R² | **0.45** | 0.00 |
| Correct risk band | **57%** (94% within one band) | 40% |
| High-risk people caught | **22 of 36 (61%)** | 0 of 36 |

**Overfitting check:** training error is 14.4, cross-validated error 14.9 and test error 15.6. These are close together, and the learning curve shows the training and validation curves converging. The model generalises rather than memorising.

**Model selection** used repeated 5-fold cross-validation on the training data only:

| Model | CV MAE |
|---|---|
| Baseline | 20.2 |
| **Ridge regression** (α = 100) | **14.9** |
| Gradient boosting (depth 2) | 15.4 |
| Random forest (depth 4) | 15.5 |

The simple linear model won. With 481 people, more flexible models start fitting noise.

**What drives the score** (permutation importance on the test set): comparing yourself to others on social media matters most, followed by getting distracted by it, feeling restless without it, and purposeless use. *How* people use social media predicts symptoms better than *how long* they use it.

### Honest limitations

- R² of 0.45 means the habits explain under half of the differences in symptoms. Sleep, work, money and health also matter. This is a screening estimate, **not a diagnosis**.
- Predictions regress toward the middle. The tuned cut-offs (45/62) compensate, but the result is a trade-off, not a free gain. On the test set, overall band accuracy is 57% with either 40/70 or 45/62. The tuned limits catch more High-risk people (22 of 36 instead of 14) and more Low-risk people (13 of 22 instead of 10), but label fewer Moderate people correctly (20 of 39 instead of 31). In cross-validation on the training data, the tuned limits raised band accuracy from 55% to 60%. The test set did not confirm that gain, so treat it as uncertain.
- The data is self-reported and cross-sectional (one point in time), so it shows **association, not causation**.
- Respondents are mostly university students aged 18–26. Predictions for very different groups are less reliable.

---

## Project structure

```
├── data/
│   ├── smmh.csv                 # survey dataset
│   └── holdout_unseen.csv       # the 97 test-set rows (written by train.py)
├── burnout/
│   ├── features.py              # feature + target definitions (shared by everything)
│   └── predictor.py             # loads the model, validates input, builds the report
├── models/
│   ├── burnout_model.joblib     # trained pipeline (preprocessing + model)
│   └── model_card.json          # metrics, CV results, error range, importances
├── static/plots/                # charts generated by train.py
├── templates/index.html         # dashboard
├── train.py                     # full training + evaluation pipeline
├── predict.py                   # score a CSV of new responses from the command line
├── app.py                       # Flask dashboard + JSON API
└── requirements.txt
```

---

## Usage

```bash
pip install -r requirements.txt
```

Retrain the model and regenerate the charts (about one minute):

```bash
python train.py
```

Start the dashboard, then open http://localhost:5000:

```bash
python app.py
```

Score a CSV of new survey responses:

```bash
python predict.py data/holdout_unseen.csv -o scored.csv
```

The dashboard has two parts:

1. **Individual score:** fill in your habits to get your score, risk band, likely range, percentile compared with the survey, and which habits push your score up or down.
2. **Batch scoring:** upload a CSV in the survey's format. If the file also contains the symptom answers, the dashboard compares its predictions with the real scores.

### API

`POST /api/predict`

```json
{
  "age": 22, "gender": "Female", "relationship": "Single", "occupation": "University Student",
  "daily_time": "Between 3 and 4 hours",
  "platforms": ["Instagram", "YouTube"],
  "purposeless_use": 4, "distracted_by_sm": 4, "restless_without_sm": 3,
  "social_comparison": 4, "comparison_feeling": 2, "validation_seeking": 3
}
```

`daily_time` takes one of: `Less than an Hour`, `Between 1 and 2 hours`, `Between 2 and 3 hours`, `Between 3 and 4 hours`, `Between 4 and 5 hours`, or `More than 5 hours`. The other habit fields are integers from 1 to 5. Invalid input returns HTTP 400 with a list of errors.

Response:

```json
{ "score": 68.6, "band": "High", "range": [45.1, 92.2], "percentile": 63,
  "drivers": [{ "label": "Compare yourself to others on social media", "value": 4, "typical": 3, "effect": 3.7 }, "..."] }
```

`POST /api/predict_csv` (multipart field `file`) scores a whole CSV.

---

## License

MIT
