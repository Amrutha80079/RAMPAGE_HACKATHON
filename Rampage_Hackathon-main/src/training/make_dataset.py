import os
import pandas as pd
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42

RAW_PATH = "data/raw_tickets.csv"
TRAIN_PATH = "data/train.csv"
VAL_PATH = "data/val.csv"
TEST_PATH = "data/test.csv"

SUBJECT_COL = "subject"
BODY_COL = "body"
QUEUE_COL = "queue"
PRIORITY_COL = "priority"
LANG_COL = "language"  # present in your data

MIN_TEXT_LEN = 20
MIN_QUEUE_COUNT = 50   # merge rare queues -> "other" (stabilizes training)

def clean_str(s):
    if pd.isna(s):
        return ""
    return str(s).strip()

def main():
    os.makedirs("data", exist_ok=True)

    df = pd.read_csv(RAW_PATH)

    # Keep only triage-time fields + labels (drop answer/tags to avoid leakage/noise)
    keep = [SUBJECT_COL, BODY_COL, QUEUE_COL, PRIORITY_COL, LANG_COL]
    df = df[keep].copy()

    # Basic cleanup
    for c in keep:
        df[c] = df[c].map(clean_str)

    # Build final text field
    df["text"] = (df[SUBJECT_COL] + " " + df[BODY_COL]).str.replace(r"\s+", " ", regex=True).str.strip()
    df = df[df["text"].str.len() >= MIN_TEXT_LEN].copy()

    # Normalize labels
    df["queue_label"] = df[QUEUE_COL].str.lower().str.strip()
    df["priority_label"] = df[PRIORITY_COL].str.lower().str.strip()
    df["language"] = df[LANG_COL].str.lower().str.strip()

    # Drop missing labels
    df = df[(df["queue_label"] != "") & (df["priority_label"] != "")].copy()

    # Merge rare queues into "other"
    vc = df["queue_label"].value_counts()
    rare = vc[vc < MIN_QUEUE_COUNT].index
    df.loc[df["queue_label"].isin(rare), "queue_label"] = "other"

    # Split: 60/20/20, stratified by queue to preserve distribution across splits [web:259]
    train_df, temp_df = train_test_split(
        df,
        test_size=0.40,
        random_state=RANDOM_STATE,
        stratify=df["queue_label"],
    )
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        random_state=RANDOM_STATE,
        stratify=temp_df["queue_label"],
    )

    out_cols = ["text", "queue_label", "priority_label", "language"]
    train_df[out_cols].to_csv(TRAIN_PATH, index=False)
    val_df[out_cols].to_csv(VAL_PATH, index=False)
    test_df[out_cols].to_csv(TEST_PATH, index=False)


    print("Saved:")
    print(" -", TRAIN_PATH, train_df.shape)
    print(" -", VAL_PATH, val_df.shape)
    print(" -", TEST_PATH, test_df.shape)
    print("Queue classes (train):", train_df["queue_label"].nunique())
    print("Priority classes (train):", train_df["priority_label"].nunique())

if __name__ == "__main__":
    main()
