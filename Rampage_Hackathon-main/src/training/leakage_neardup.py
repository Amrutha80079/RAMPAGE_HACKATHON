import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

TRAIN_PATH = "data/train.csv"
VAL_PATH = "data/val.csv"
TEXT_COL = "text"

# Tune: 0.90–0.97 depending on how strict you want to be
THRESH = 0.93

train = pd.read_csv(TRAIN_PATH)
val = pd.read_csv(VAL_PATH)

tr = train[TEXT_COL].astype(str).tolist()
va = val[TEXT_COL].astype(str).tolist()

vec = TfidfVectorizer(ngram_range=(1,2), min_df=2, max_features=20000)
Xtr = vec.fit_transform(tr)
Xva = vec.transform(va)

sims = linear_kernel(Xva, Xtr)   # cosine similarity because TF-IDF is L2-normalized by default
max_sim = sims.max(axis=1)

hits = (max_sim >= THRESH).sum()
print(f"[Leakage] Near-duplicate val texts with similarity >= {THRESH}: {hits}/{len(val)}")
print("Top-10 max similarities:", sorted(max_sim, reverse=True)[:10])
