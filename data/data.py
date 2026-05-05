import pandas as pd


df1 = pd.read_csv("./data/healthcare_disease_dataset.csv")


new_df = df1[["disease", "updated"]]
# new_df[["Disease","Symptom"]] = df1[["disease", "updated"]]
# new_df.drop(columns=["disease","updated"])
new_df.to_csv("./data/output/healthcare.csv",index=False)

print(new_df[["disease", "updated"]].sample(10))
