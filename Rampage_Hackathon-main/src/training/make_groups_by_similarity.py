import os
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

DATA_PATH = "data/all.csv"     # create by concatenating train+val (below)
TEXT_COL = "text"
OUT_PATH = "data/all_with_group.csv"

THRESH = 0.93
MAX_FEATS = 20000

class DSU:
    def __init__(self, n):
        self.p = list(range(n))
        self.r = [0]*n
    def find(self, a):
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a
    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra == rb: return
        if self.r[ra] < self.r[rb]: ra, rb = rb, ra
        self.p[rb] = ra
        if self.r[ra] == self.r[rb]: self.r[ra] += 1

def main():
    df = pd.read_csv(DATA_PATH).reset_index(drop=True)
    texts = df[TEXT_COL].astype(str).tolist()

    vec = TfidfVectorizer(ngram_range=(1,2), min_df=2, max_features=MAX_FEATS)
    X = vec.fit_transform(texts)

    dsu = DSU(len(df))

    # O(n^2) is too big normally, but your data size seems manageable.
    # We do it in blocks to keep memory sane.
    block = 500
    for i0 in range(0, len(df), block):
        i1 = min(len(df), i0 + block)
        sims = linear_kernel(X[i0:i1], X)   # cosine similarity
        for i in range(i1 - i0):
            row = sims[i]
            hits = np.where(row >= THRESH)[0]
            a = i0 + i
            for b in hits:
                if a != b:
                    dsu.union(a, int(b))

    groups = [dsu.find(i) for i in range(len(df))]
    df["sim_group"] = groups
    df.to_csv(OUT_PATH, index=False)
    print("Saved:", OUT_PATH)
    print("Num groups:", len(set(groups)))

if __name__ == "__main__":
    main()
