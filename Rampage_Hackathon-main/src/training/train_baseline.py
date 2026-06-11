import os
import json
import pandas as pd
import joblib

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, classification_report, f1_score

RANDOM_STATE = 42

TRAIN_PATH = "data/train.csv"
VAL_PATH = "data/val.csv"

ARTIFACTS_DIR = "artifacts"
os.makedirs(ARTIFACTS_DIR, exist_ok=True)

def build_pipeline():
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            max_features=10000,
            ngram_range=(1, 2),
            min_df=2
        )),
        ("clf", LogisticRegression(
            max_iter=3000,
            random_state=RANDOM_STATE,
            class_weight="balanced",   # key fix for imbalance [web:192]
            solver="lbfgs"
        ))
    ])

def eval_and_save(name, model, X_val, y_val):
    y_pred = model.predict(X_val)

    cm = confusion_matrix(y_val, y_pred)
    f1w = f1_score(y_val, y_pred, average="weighted")

    # zero_division=0 avoids warning spam for classes with no predicted samples [web:374]
    report = classification_report(y_val, y_pred, digits=3, zero_division=0)

    metrics = {
        "model": name,
        "weighted_f1": float(f1w),
        "labels": sorted(pd.Series(y_val).unique().tolist()),
        "confusion_matrix": cm.tolist(),
        "classification_report_text": report,
    }

    with open(os.path.join(ARTIFACTS_DIR, f"baseline_metrics_{name}.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"\n===== {name.upper()} =====")
    print("Weighted F1:", round(f1w, 4))
    print("Confusion matrix:\n", cm)
    print("Report:\n", report)

def main():
    train_df = pd.read_csv(TRAIN_PATH)
    val_df = pd.read_csv(VAL_PATH)

    # Safety check: ensure expected columns exist
    required = {"text", "queue_label", "priority_label"}
    missing_train = required - set(train_df.columns)
    missing_val = required - set(val_df.columns)
    if missing_train or missing_val:
        raise ValueError(f"Missing columns. Train missing={missing_train}, Val missing={missing_val}")

    X_train = train_df["text"].astype(str).values
    X_val = val_df["text"].astype(str).values

    # ---- TEAM/QUEUE MODEL ----
    y_train_queue = train_df["queue_label"].astype(str).values
    y_val_queue = val_df["queue_label"].astype(str).values

    team_model = build_pipeline()
    team_model.fit(X_train, y_train_queue)

    joblib.dump(team_model, os.path.join(ARTIFACTS_DIR, "baseline_model_team.joblib"))
    eval_and_save("team", team_model, X_val, y_val_queue)

    # ---- PRIORITY MODEL ----
    y_train_pri = train_df["priority_label"].astype(str).values
    y_val_pri = val_df["priority_label"].astype(str).values

    pri_model = build_pipeline()
    pri_model.fit(X_train, y_train_pri)

    joblib.dump(pri_model, os.path.join(ARTIFACTS_DIR, "baseline_model_priority.joblib"))
    eval_and_save("priority", pri_model, X_val, y_val_pri)

    print("\nSaved models + metrics to artifacts/")

if __name__ == "__main__":
    main()
