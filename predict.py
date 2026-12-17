"""
Score new survey responses with the trained model.

Usage:
    python predict.py data/holdout_unseen.csv            # prints a summary
    python predict.py new_responses.csv -o scored.csv   # also saves the scores

The CSV must use the survey's original column names. If it also contains the
five symptom questions, the script reports how accurate the predictions were.
"""

import argparse

import pandas as pd

from burnout.predictor import BurnoutPredictor


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv")
    ap.add_argument("-o", "--output")
    args = ap.parse_args()

    raw = pd.read_csv(args.csv)
    result = BurnoutPredictor().predict_survey_csv(raw)
    scored = pd.DataFrame(result["rows"])
    print(f"Scored {result['n']} respondents")
    print("Predicted bands:", result["band_counts"])
    if "evaluation" in result:
        e = result["evaluation"]
        print(f"MAE {e['mae']:.2f} (baseline {e['baseline_mae']:.2f}), band accuracy {e['band_accuracy']:.1%}")
    print(scored.head(10).to_string(index=False))
    if args.output:
        pd.concat([raw.reset_index(drop=True), scored], axis=1).to_csv(args.output, index=False)
        print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
