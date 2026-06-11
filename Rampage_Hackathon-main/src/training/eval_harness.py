import os, json, re, random
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.model_selection import GroupShuffleSplit
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import f1_score, classification_report

RANDOM_STATE = 42
random.seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)

TRAIN_PATH = "data/train.csv"
VAL_PATH = "data/val.csv"     # used only for leakage checks; CV drives selection
ART = "artifacts"
OUT = f"{ART}/leaderboard.json"
os.makedirs(ART, exist_ok=True)

TEXT_COL = "text"
TEAM_COL = "queue_label"
PRI_COL = "priority_label"

# OPTIONAL: set to a real column if you have it (customer_id/thread_id/etc.)
GROUP_COL = None  # e.g. "customer_id"

def normalize_text(s: str) -> str:
    s = str(s).lower()
    s = re.sub(r"\s+", " ", s).strip()
    return s

def typo_noise(s: str, p=0.08):
    # Randomly drop/swap characters to simulate typos.
    s = list(str(s))
    i = 0
    while i < len(s) - 1:
        if random.random() < p:
            r = random.random()
            if r < 0.33:
                # drop char
                s.pop(i)
                continue
            elif r < 0.66:
                # swap with next
                s[i], s[i+1] = s[i+1], s[i]
                i += 2
                continue
            else:
                # replace with random letter
                s[i] = random.choice(list("abcdefghijklmnopqrstuvwxyz"))
        i += 1
    return "".join(s)

def leakage_report(train_df, val_df):
    tr_norm = train_df[TEXT_COL].astype(str).map(normalize_text)
    va_norm = val_df[TEXT_COL].astype(str).map(normalize_text)

    tr_set = set(tr_norm.tolist())
    dup_exact = sum(t in tr_set for t in va_norm.tolist())
    print(f"[Leakage] Exact duplicate texts in val that appear in train: {dup_exact}/{len(val_df)}")

def build_pipe(model):
    return Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("clf", model),
    ])

def get_cv(y, groups=None):
    if groups is not None:
        # one holdout split repeated via different seeds is more complex;
        # for hackathon, do a group holdout once for model selection.
        gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_STATE)
        return list(gss.split(np.zeros(len(y)), y, groups=groups))
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

def grid_for(model_name):
    # small but meaningful search space
    base_tfidf = {
        "tfidf__max_features": [5000, 10000, 20000],
        "tfidf__ngram_range": [(1,1), (1,2)],
        "tfidf__min_df": [1, 2],
    }
    if model_name == "logreg":
        grid = dict(base_tfidf)
        grid.update({
            "clf__C": [0.5, 1.0, 2.0, 4.0],
            "clf__class_weight": [None, "balanced"],
        })
        return grid
    if model_name == "linearsvc":
        grid = dict(base_tfidf)
        grid.update({
            "clf__C": [0.5, 1.0, 2.0, 4.0],
        })
        return grid
    raise ValueError("unknown model")

def run_task(df, y_col, task_name):
    X = df[TEXT_COL].astype(str).values
    y = df[y_col].astype(str).values

    groups = df[GROUP_COL].values if (GROUP_COL and GROUP_COL in df.columns) else None
    cv = get_cv(y, groups=groups)

    candidates = {
        "LogisticRegression": build_pipe(LogisticRegression(max_iter=3000, solver="lbfgs", random_state=RANDOM_STATE)),
        "LinearSVC": build_pipe(LinearSVC(max_iter=6000, random_state=RANDOM_STATE)),
    }
    grids = {
        "LogisticRegression": grid_for("logreg"),
        "LinearSVC": grid_for("linearsvc"),
    }

    rows = []
    for name, pipe in candidates.items():
        gs = GridSearchCV(
            pipe,
            param_grid=grids[name],
            scoring="f1_weighted",
            cv=cv,
            n_jobs=-1,
            verbose=0,
        )
        gs.fit(X, y)

        best = gs.best_estimator_
        best_params = gs.best_params_
        best_cv = float(gs.best_score_)

        # Stress test: evaluate on same data via refit predictions (not CV, but good signal)
        pred_clean = best.predict(X)
        f1_clean = float(f1_score(y, pred_clean, average="weighted"))

        X_noisy = np.array([typo_noise(t) for t in X])
        pred_noisy = best.predict(X_noisy)
        f1_noisy = float(f1_score(y, pred_noisy, average="weighted"))

        rows.append({
            "task": task_name,
            "model": name,
            "best_cv_f1_weighted": best_cv,
            "train_f1_weighted": f1_clean,
            "typo_stress_f1_weighted": f1_noisy,
            "typo_drop": f1_clean - f1_noisy,
            "best_params": best_params,
        })

        # Save best estimator per task+model
        import joblib
        joblib.dump(best, f"{ART}/best_{task_name}_{name}.joblib")

        print(f"\n[{task_name}] {name}")
        print("best_cv_f1_weighted:", best_cv)
        print("typo_stress_f1_weighted:", f1_noisy)
        print("best_params:", best_params)
        print(classification_report(y, pred_clean, digits=3, zero_division=0))

    return rows

def main():
    train_df = pd.read_csv(TRAIN_PATH)
    val_df = pd.read_csv(VAL_PATH)
    leakage_report(train_df, val_df)

    rows = []
    rows += run_task(train_df, TEAM_COL, "TEAM")
    rows += run_task(train_df, PRI_COL, "PRIORITY")

    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)
    print("\nSaved leaderboard:", OUT)

if __name__ == "__main__":
    main()
