import pandas as pd

df1 = pd.read_csv("./data/output/disease_symptoms.csv")
df2 = pd.read_csv("./data/output/extracted_ComlambianUniversity.csv")
df3 = pd.read_csv("./data/output/healthcare.csv")
df4 = pd.read_csv("./data/output/new_df.csv")

new_df = pd.concat([df1,df2,df3,df4])
new_df.dropna().to_csv("./data/dataset/new_df.csv",index=False)
print(new_df.sample(10))