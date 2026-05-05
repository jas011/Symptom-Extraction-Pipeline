import pandas as pd
import re

def normalize(term):
    term = term.lower()
    term = term.replace("_"," ")
    term = re.sub(r"[^a-z\s]", "", term)
    term = " ".join(term.split())
    return term

CU = pd.read_csv("./src/dataCleaning/data.csv")
df = pd.read_json("./src/data/master_symptoms_gpt.json")
new = pd.read_csv("./src/data/Structured_Data_disease_symptoms.csv")


df['term'] = df["symptoms"].apply(normalize)






def to_feature(term:str):
    noise_words = [
    "patient",
    "history",
    "belief",
    "episode",
    "event",
    "procedure",
    "feature"
]
    pattern = r'\b(?:' + '|'.join(noise_words) + r')\b'
    found = bool(re.search(pattern, term))
    if found:
        return ""
    return term.lower()

df["feature"] = df["term"]

sym1 = list[str](CU["extracted"].values)
sym2 = list[str](df["feature"].values)

sym3 = list[str]()

for s in new["Symptom"].values:
    values = s.split(",")
    for v in values:
        sym3.append(v)

newFeatureList = pd.DataFrame(sym1+sym2+sym3,None,columns=["features"],dtype=str)

newFeatureList["features"] = newFeatureList["features"].apply(to_feature)

newFeatureList.drop_duplicates(subset="features").to_csv("./src/data/features.csv",index=False)