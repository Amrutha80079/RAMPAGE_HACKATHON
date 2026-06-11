import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.metrics import f1_score

TRAIN_PATH = "data/train.csv"
VAL_PATH = "data/val.csv"
RANDOM_STATE = 42

def make_pipe(model):
    return Pipeline([
        ("tfidf", TfidfVectorizer(max_features=10000, ngram_range=(1, 2), min_df=2)),
        ("clf", model)
    ])

def eval_task(y_col, task_name):
    train_df = pd.read_csv(TRAIN_PATH)
    val_df = pd.read_csv(VAL_PATH)

    X_train = train_df["text"].astype(str).values
    y_train = train_df[y_col].astype(str).values
    X_val = val_df["text"].astype(str).values
    y_val = val_df[y_col].astype(str).values

    models = {
        "LogReg_balanced": LogisticRegression(
            max_iter=3000, random_state=RANDOM_STATE, class_weight="balanced", solver="lbfgs"
        ),
        "MultinomialNB": MultinomialNB(),
        "LinearSVC": LinearSVC(random_state=RANDOM_STATE, max_iter=5000),
    }

    print(f"\n=== {task_name} ({y_col}) ===")
    for name, clf in models.items():
        pipe = make_pipe(clf)
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_val)
        f1w = f1_score(y_val, pred, average="weighted")
        print(f"{name:16s}  weighted_f1={f1w:.4f}")

def main():
    eval_task("queue_label", "TEAM")
    eval_task("priority_label", "PRIORITY")

if __name__ == "__main__":
    main()
