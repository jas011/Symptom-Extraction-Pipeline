import pandas as pd
import numpy as np

df = pd.read_csv('dataset_cleaned.csv')
# print(diseases.head())
# print()

symptom_columns = df.columns.tolist();

# Get all unique symptoms properly (handle real NaN values)
all_symptoms = pd.unique(df[symptom_columns].values.ravel());
all_symptoms = [s for s in all_symptoms  if pd.notna(s)];

# Create one-hot encoded symptom matrix efficiently
new_df = pd.DataFrame(0, index=df.index, columns=all_symptoms);

for col in symptom_columns:
    new_df = new_df.add(pd.get_dummies(df[col]), fill_value=0)

disease = df["Disease"]

# Merge if you want to keep original columns like Disease
df_final = pd.concat([disease, new_df], axis=1)
# df_final = df_final.groupby("Disease").max().reset_index()

# If you want to remove original symptom columns:
# df_final = df_final.drop(columns=symptom_columns)
print(df_final.shape)
df_final.to_csv("newSample.csv", index=False)

print(df_final.head(10))
    

# (304, 173) befor 
# 41,173