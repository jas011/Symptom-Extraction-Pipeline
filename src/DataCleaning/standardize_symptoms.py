import pandas as pd
import re

print("Standardizing symptoms...")

def Preprocessing(text):
    text = text.lower()
    text = re.sub("_"," ",text)
    text = [t.strip() for t in text.split(" ") if t.strip()]
    text = " ".join(text)
    return text

symptomsSet = set[str]()
df = pd.read_csv("./data/output/features.csv")
# for index, row in df.iterrows():
#     symptoms = row["symptom"].split(",")

#     for symptom in symptoms:
#         symptomsSet.add(symptom.lower())


new_df = pd.DataFrame(list(df["features"].values),None,columns=["symptoms"],dtype=str);



from sympy.printing.pretty.pretty import annotated
from transformers import (
    pipeline,
    AutoTokenizer,
    AutoModelForTokenClassification
)



# ════════════════════════════════════════════════════════════════
# CONFIG
# ════════════════════════════════════════════════════════════════

MODEL_NAME        = "d4data/biomedical-ner-all"
CONFIDENCE_CUTOFF = 0.65
MIN_SYMPTOM_FREQ  = 2


# ════════════════════════════════════════════════════════════════
# STEP 1 — LOAD BIOBERT
# ════════════════════════════════════════════════════════════════

def load_biobert():
    print("Loading BioBERT model...")
    print("First run downloads ~400MB\n")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model     = AutoModelForTokenClassification.from_pretrained(MODEL_NAME)

    ner = pipeline(
        task                 = "ner",
        model                = model,
        tokenizer            = tokenizer,
        aggregation_strategy = "simple",
        device               = -1
    )

    print("BioBERT loaded ✓\n")
    return ner

def run_ner(sentence: str, ner_model) -> str:
    if not sentence.strip():
        return []
    try:
        entities = ner_model(sentence)
        
    except Exception as e:
        print(f"  NER error: {str(e)[:50]}")
    
    labels = list()
    symptoms = []
    anot = []
    for ent in entities:
       label = ent.get("entity_group", "")
       word = ent.get("word", "")
       if 'Sign_symptom' == label:
          symptoms.append(word)
       if 'Biological_structure' == label:
           anot.append(word)
       labels.append(label)
    if 'Sign_symptom' in labels:
        s = any([s for s in symptoms if "#" in s])
        a = any([s for s in anot if "#" in s])
        
        if (s): s = "".join([s.replace("#","") for s in symptoms])
        else: s = " ".join([s for s in symptoms])
        
        if (a): a = "".join([s.replace("#","") for s in anot])
        else: a = " ".join([s for s in anot])
        
        print(sentence)
        return sentence
        

ner_model = load_biobert()
new_df["extracted"] = new_df["symptoms"].apply(lambda text: run_ner(text,ner_model))
new_df.drop(columns=["symptoms"])
extracted = new_df.loc[
    new_df['extracted'].notna() & (new_df['extracted'] != ""), 
    ['extracted']
]
extracted.to_csv("data.csv",index=False)


print(new_df.shape,new_df.head())


