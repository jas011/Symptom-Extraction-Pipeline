import pandas as pd
from sklearn.preprocessing import MultiLabelBinarizer

df = pd.read_csv("index1.csv")

# convert comma separated string into list
df["canonicals"] = df["canonicals"].fillna("").apply(
    lambda x: [i.strip() for i in x.split(",") if i.strip()]
)

# apply one-hot encoding
mlb = MultiLabelBinarizer()
encoded = pd.DataFrame(
    mlb.fit_transform(df["canonicals"]),
    columns=mlb.classes_,
    index=df.index
)

# merge with original dataframe if needed
df_final = pd.concat([df["Disease"], encoded], axis=1)
df_final.to_csv("newSample1.csv",index=False)

print(df_final.head())
    