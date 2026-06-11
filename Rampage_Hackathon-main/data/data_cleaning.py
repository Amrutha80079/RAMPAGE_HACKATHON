import pandas as pd
df = pd.read_csv("data/raw_tickets.csv")
print("shape:", df.shape)
print("columns:", df.columns.tolist())
print(df.head(3))
