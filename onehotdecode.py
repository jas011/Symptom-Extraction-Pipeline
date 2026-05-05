from collections import defaultdict
import pandas as pd

from src.DataCleaning.SapBert.predict import predict,load_model



tokenizer, model, device = load_model()

def process_symptom(symptoms:str):
    print(symptoms)
    s = str(symptoms).split(",")
    
    new_s = []
    for sym in s:
        c = predict(sym,tokenizer, model, device)
        if c is not None:
            new_s.append(c)
        else: new_s.append(sym) 
    print(new_s)
    return " ,".join([s for s in new_s if s is not None])


dis_col = "Disease"


def decode(df):
    symptoms = []
    diseases = []
    
    for _,row in df.iterrows():
        symptoms_raw = [sym for [sym,v] in row.items() if v  == 1]
        symptoms_raw = ", ".join([sym.replace("_"," ") for sym in symptoms_raw ])
        disease = row[dis_col]
        
        diseases.append(disease)
        symptoms.append(symptoms_raw)

    data = dict({"Disease":diseases,
        "Symptom":symptoms})

    new_df = pd.DataFrame(data)
    return new_df




# df1 = pd.read_csv("dataset_augmented.csv")
# # df2 = pd.read_csv("cleaned_dataset_basic.csv")

# new_df1 = decode(df1)
# # new_df2 = decode(df2)

# new_df = pd.concat([new_df1], axis=0, ignore_index=False)

# # new_df["canonicals"] = new_df["Symptom"].apply(process_symptom)

# new_df.to_csv("./data/new_df.csv",index=False)
# # print(df.shape)

# # import pandas as pd
# # new_df = pd.read_csv("out.csv")
# # new_df.drop(columns=["Unnamed"]).to_csv("out.csv",index=False)
# # new_df.to_csv("out.csv",index=False)

df1 = pd.read_csv("./data/output/dataset/new_df.csv")
df1["canonicals"] = df1["Symptom"].apply(process_symptom)
df1.to_csv("./data/dataset/index.csv",index=False)


    