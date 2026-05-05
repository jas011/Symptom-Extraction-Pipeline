import pandas as pd
from nlp.nlp import Preprocessing

df = pd.read_csv("./mayo/mayoclinic.csv")
pd.set_option('display.max_columns', None)     # show all columns
pd.set_option('display.width', None)           # auto-detect width
pd.set_option('display.max_colwidth', None)    # show full text in each column
# print(df.sample(10))
# print(df.columns)

def Extraction(data):
    text = data.lower()
    text = text.replace("\r\n")
    
    
    print(text)
# print(df["Symptoms"].head())
print(df["Symptoms"].head().apply(Preprocessing))
# '''
# Symptoms ofAFibmay include:\r\nFeelings of a fast, fluttering or pounding heartbeat, called palpitations.
# \r\nChest pain.\r\nDizziness.\r\nFatigue.\r\nLightheadedness.\r\nReduced ability to exercise.\r\nShortness of breath.\r\nWeakness.
# \r\nSome people with atrial fibrillation (AFib) don't notice any symptoms.\r\nAtrial fibrillation may be:
# \r\nOccasional, also called paroxysmal atrial fibrillation.AFibsymptoms come and go.
# The symptoms usually last for a few minutes to hours. Some people have symptoms for as long as a week. The episodes can happen repeatedly. Symptoms might go away on their own.
# Some people with occasionalAFibneed treatment.
# \r\nPersistent.The irregular heartbeat is constant. The heart rhythm does not reset on its own. If symptoms occur, medical treatment is needed to correct the heart rhythm.
# \r\nLong-standing persistent.This type ofAFibis constant and lasts longer than 12 months. Medicines or a procedure are needed to correct the irregular heartbeat.
# \r\nPermanent.In this type of atrial fibrillation, the irregular heart rhythm can't be reset. Medicines are needed to control the heart rate and to prevent blood clots.

# '''


# import pandas as pd

# df = pd.read_csv("./mayo/mayoclinic.csv")

# # Define what to do for ONE row
# def extract_symptoms(text):
#     if pd.isna(text):           # skip empty cells
#         return []
#     lines = text.split("\r\n") # split by line breaks
#     symptoms = []
#     for line in lines:
#         line = line.strip().lower()
#         line = line.replace(".", "")
#         if len(line) > 3 and len(line) < 60:  # reasonable symptom length
#             symptoms.append(line)
#     return symptoms

# # Apply to ALL rows at once
# df["symptoms_list"] = df["Symptoms"].apply(extract_symptoms)

# # See results
# print(df[["disease", "symptoms_list"]].head())