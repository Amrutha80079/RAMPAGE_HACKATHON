import os
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

IN_PATH = "data/all_with_group.csv"
OUT_TRAIN = "data/train_noleak.csv"
OUT_VAL = "data/val_noleak.csv"

GROUP_COL = "sim_group"
TEST_SIZE = 0.20
RANDOM_STATE = 42

def main():
    df = pd.read_csv(IN_PATH)

    gss = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    train_idx, val_idx = next(gss.split(df, groups=df[GROUP_COL]))

    train_df = df.iloc[train_idx].reset_index(drop=True)
    val_df = df.iloc[val_idx].reset_index(drop=True)

    # Save
    train_df.to_csv(OUT_TRAIN, index=False)
    val_df.to_csv(OUT_VAL, index=False)

    # Sanity: no group overlap
    tr_g = set(train_df[GROUP_COL].tolist())
    va_g = set(val_df[GROUP_COL].tolist())
    overlap = len(tr_g.intersection(va_g))

    print("Saved:", OUT_TRAIN, OUT_VAL)
    print("Rows:", len(train_df), len(val_df))
    print("Group overlap (must be 0):", overlap)

if __name__ == "__main__":
    main()
