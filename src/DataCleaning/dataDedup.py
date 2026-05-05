import pandas as pd

df = pd.read_csv("./src/data/features.csv")
df["features"] = df["features"].apply(lambda t: t.strip())
df.drop_duplicates(subset="features").to_csv("./src/data/features.csv",index=False)