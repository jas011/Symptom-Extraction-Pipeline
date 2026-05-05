import pandas as pd

def extractdata(df,disease_column,symptoms_column,output_file,isOutput=True):

    print(df[[disease_column,symptoms_column]].head())

    print(df.columns)

    print(df.shape)

    print(df.info())

    print(df.describe())
    if isOutput:
        df[[disease_column,symptoms_column]].to_csv(output_file, index=False)
    
df = pd.read_json("src/data/symptoms.json")
extractdata(df,disease_column="disease",symptoms_column="symptom",output_file="src/dataCleaning/extracted_ComlambianUniversity.csv")