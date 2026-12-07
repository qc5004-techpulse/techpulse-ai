"""Agreement and evaluation script for the TechPulse AI gold set.

Run after both annotators have finished:

    python3 gold_eval.py

It reports Cohen's kappa between the two annotators, the raw agreement, and how
often VADER and the trained model agree with the human labels. Comments on which
the two annotators disagree are excluded from the model evaluation and listed
separately.
"""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix

LABELS = ["Negative", "Neutral", "Positive"]

path_a = Path("gold_labeled_A.csv")
path_b = Path("gold_labeled_B.csv")
if not (path_a.exists() and path_b.exists()):
    raise SystemExit("Both gold_labeled_A.csv and gold_labeled_B.csv are required.")

annotator_a = pd.read_csv(path_a).set_index("comment_id")["label_annotator_a"]
annotator_b = pd.read_csv(path_b).set_index("comment_id")["label_annotator_b"]
shared = annotator_a.index.intersection(annotator_b.index)
annotator_a, annotator_b = annotator_a.loc[shared], annotator_b.loc[shared]

print(f"Comments labelled by both annotators: {len(shared)}")
print(f"Cohen's kappa: {cohen_kappa_score(annotator_a, annotator_b, labels=LABELS):.3f}")
print(f"Raw agreement: {(annotator_a == annotator_b).mean():.1%}")

agreed = annotator_a.where(annotator_a == annotator_b)
sample = pd.read_csv("gold_sample_600.csv").set_index("comment_id").loc[shared]
sample["human_label"] = agreed

usable = sample[sample["human_label"].notna()]
print(f"Comments with an agreed label: {len(usable)}")

vader_accuracy = (usable["label_vader"] == usable["human_label"]).mean()
print(f"VADER agreement with the agreed human label: {vader_accuracy:.1%}")
print(pd.crosstab(usable["human_label"], usable["label_vader"]))

if Path("techpulse_model.joblib").exists():
    import techpulse_core as core
    from scipy.sparse import csr_matrix, hstack

    bundle = joblib.load("techpulse_model.joblib")
    blocks = {key: bundle[key] for key in ("word_tfidf", "char_tfidf", "scaler")
              if key in bundle}
    cleaned = usable["text"].map(core.preprocess_text)
    matrix = blocks["word_tfidf"].transform(cleaned)
    if "char_tfidf" in blocks:
        matrix = hstack([matrix, blocks["char_tfidf"].transform(cleaned)]).tocsr()
    if "scaler" in blocks:
        matrix = hstack([matrix, csr_matrix(
            blocks["scaler"].transform(core.handcrafted_features(usable["text"])))]).tocsr()

    predictions = bundle["model"].predict(matrix)
    print(f"Model agreement with the agreed human label: "
          f"{(predictions == usable['human_label']).mean():.1%}")
    print(pd.crosstab(usable["human_label"], predictions))

disagreements = sample[sample["human_label"].isna()]
disagreements.to_csv("gold_disagreements.csv")
print(f"Annotator disagreements written to gold_disagreements.csv ({len(disagreements)})")
