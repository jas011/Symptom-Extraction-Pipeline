import json
import pandas as pd

# ── LOAD ──────────────────────────────────────────────────────
with open("symptoms.json", "r") as f:
    raw = json.load(f)

df = pd.DataFrame(raw)
print(df.head())

print(f"Diseases before cleaning: {len(raw)}")

# ── STEP 1: Fix inverted disease names ────────────────────────
DISEASE_NAME_FIXES = {
    "failure heart congestive"                        : "congestive heart failure",
    "accident cerebrovascular"                        : "stroke",
    "insufficiency renal"                             : "renal insufficiency",
    "failure kidney"                                  : "kidney failure",
    "failure heart"                                   : "heart failure",
    "malignant neoplasms, primary malignant neoplasm" : "malignant neoplasm",
    "malignant neoplasms"                             : "malignant neoplasm",
    "depression mental, depressive disorder"          : "depression",
    "coronary arteriosclerosis, coronary heart disease": "coronary heart disease",
    "septicemia, systemic infection, sepsis (invertebrate)": "sepsis",
    "acquired immuno-deficiency syndrome, HIV, hiv infections": "HIV/AIDS",
    "malignant neoplasm of breast, carcinoma breast"  : "breast cancer",
    "malignant neoplasm of lung, carcinoma of lung"   : "lung cancer",
    "malignant tumor of colon, carcinoma colon"       : "colon cancer",
    "malignant neoplasm of prostate, carcinoma prostate": "prostate cancer",
    "primary carcinoma of the liver cells"            : "liver cancer",
    "tonic-clonic epilepsy, tonic-clonic seizures"    : "epilepsy",
    "candidiasis, oral candidiasis"                   : "candidiasis",
    "cholelithiasis, biliary calculus"                : "gallstones",
    "chronic obstructive airway disease"              : "COPD",
    "effusion pericardial, pericardial effusion body substance": "pericardial effusion",
    "Pneumocystis carinii pneumonia"                  : "pneumocystis pneumonia",
    "degenerative polyarthritis"                      : "osteoarthritis",
    "anxiety state"                                   : "anxiety",
    "manic disorder"                                  : "mania",
    "benign prostatic hypertrophy"                    : "benign prostatic hyperplasia",
    "chronic alcoholic intoxication"                  : "alcohol dependence",
    "spasm bronchial"                                 : "bronchospasm",
    "adenocarcinoma"                                  : "adenocarcinoma",
    "affect labile"                                   : "labile affect",
    "edema pulmonary"                                 : "pulmonary edema",
    "embolism pulmonary"                              : "pulmonary embolism",
    "hypertension pulmonary"                          : "pulmonary hypertension",
    "emphysema pulmonary"                             : "pulmonary emphysema",
    "paroxysmal dyspnea"                              : "paroxysmal dyspnea",
    "ketoacidosis diabetic"                           : "diabetic ketoacidosis",
    "overload fluid"                                  : "fluid overload",
    "stenosis aortic valve"                           : "aortic stenosis",
    "mitral valve insufficiency"                      : "mitral valve regurgitation",
    "tricuspid valve insufficiency"                   : "tricuspid regurgitation",
    "obesity morbid"                                  : "morbid obesity",
    "deglutition disorder"                            : "swallowing difficulty",
    "pneumonia aspiration"                            : "aspiration pneumonia",
    "ulcer peptic"                                    : "peptic ulcer",
}

# ── STEP 2: Normalize symptom terms ───────────────────────────
SYMPTOM_NORMALIZER = {
    # Respiratory
    "dyspnea"                  : "shortness_of_breath",
    "dyspnea on exertion"      : "shortness_of_breath",
    "orthopnea"                : "shortness_of_breath",
    "distress respiratory"     : "shortness_of_breath",
    "labored breathing"        : "shortness_of_breath",
    "out of breath"            : "shortness_of_breath",
    "shortness of breath"      : "shortness_of_breath",
    "tachypnea"                : "rapid_breathing",
    "rale"                     : "abnormal_breath_sounds",
    "rhonchus"                 : "abnormal_breath_sounds",
    "wheezing"                 : "wheezing",
    "productive cough"         : "cough",
    "non-productive cough"     : "cough",
    "hacking cough"            : "cough",
    "haemoptysis"              : "coughing_blood",
    "hypoxemia"                : "low_oxygen",
    "hypercapnia"              : "high_co2",
    "cough"                    : "cough",

    # Cardiac
    "palpitation"              : "palpitations",
    "angina pectoris"          : "chest_pain",
    "pressure chest"           : "chest_pain",
    "chest tightness"          : "chest_tightness",
    "chest discomfort"         : "chest_pain",
    "pain chest"               : "chest_pain",
    "bradycardia"              : "slow_heartbeat",
    "syncope"                  : "fainting",
    "hypokinesia"              : "reduced_movement",

    # General
    "asthenia"                 : "weakness",
    "malaise"                  : "general_discomfort",
    "fatigue, tired"           : "fatigue",
    "fatigue"                  : "fatigue",
    "night sweat"              : "night_sweats",
    "sweat, sweating increased": "excessive_sweating",
    "chill"                    : "chills",
    "fever"                    : "fever",
    "decreased body weight"    : "weight_loss",
    "weight gain"              : "weight_gain",
    "anorexia"                 : "loss_of_appetite",
    "lethargy"                 : "lethargy",
    "unresponsiveness"         : "unresponsiveness",
    "debilitation"             : "weakness",

    # Neurological
    "headache"                 : "headache",
    "dizziness"                : "dizziness",
    "vertigo"                  : "dizziness",
    "lightheadedness"          : "lightheadedness",
    "seizure"                  : "seizures",
    "tremor"                   : "tremors",
    "numbness"                 : "numbness",
    "dysarthria"               : "slurred_speech",
    "speech slurred"           : "slurred_speech",
    "hemiplegia"               : "paralysis_one_side",
    "facial paresis"           : "facial_weakness",
    "mental status changes"    : "confusion",
    "drowsiness, sleepy"       : "drowsiness",
    "drowsiness"               : "drowsiness",
    "confusion"                : "confusion",
    "agitation"                : "agitation",
    "unsteady gait"            : "balance_problems",
    "fall"                     : "falls",
    "ataxia"                   : "balance_problems",
    "memory loss"              : "memory_loss",

    # GI
    "pain abdominal"           : "abdominal_pain",
    "nausea"                   : "nausea",
    "vomiting"                 : "vomiting",
    "diarrhea"                 : "diarrhea",
    "constipation"             : "constipation",
    "heartburn"                : "heartburn",
    "haemorrhage"              : "bleeding",
    "guaiac positive"          : "blood_in_stool",
    "ascites"                  : "abdominal_swelling",
    "distended abdomen"        : "bloating",
    "abdominal tenderness"     : "abdominal_pain",
    "satiety early"            : "early_fullness",
    "flatulence"               : "gas",

    # Urinary
    "dysuria"                  : "painful_urination",
    "hematuria"                : "blood_in_urine",
    "polyuria"                 : "frequent_urination",
    "urgency of micturition"   : "urinary_urgency",
    "oliguria"                 : "reduced_urination",
    "urge incontinence"        : "urinary_incontinence",
    "difficulty passing urine" : "difficulty_urinating",

    # Mental health
    "feeling suicidal"         : "suicidal_thoughts",
    "suicidal"                 : "suicidal_thoughts",
    "feeling hopeless"         : "hopelessness",
    "hallucinations auditory"  : "auditory_hallucinations",
    "hallucinations visual"    : "visual_hallucinations",
    "verbal auditory hallucinations": "auditory_hallucinations",
    "irritable mood"           : "irritability",
    "mood depressed"           : "depressed_mood",
    "sleeplessness"            : "insomnia",
    "weepiness"                : "crying",
    "worry"                    : "anxiety",
    "energy increased"         : "increased_energy",
    "motor retardation"        : "slowed_movement",

    # Skin
    "erythema"                 : "redness",
    "pruritus"                 : "itching",
    "ecchymosis"               : "bruising",
    "pallor"                   : "paleness",
    "redness"                  : "redness",
    "macule"                   : "skin_spots",
    "pustule"                  : "pus_filled_bumps",

    # Pain
    "pain"                     : "pain",
    "pain back"                : "back_pain",
    "pain neck"                : "neck_pain",
    "pain in lower limb"       : "leg_pain",
    "pleuritic pain"           : "chest_pain_on_breathing",
    "arthralgia"               : "joint_pain",
    "myalgia"                  : "muscle_pain",
    "polydypsia"               : "excessive_thirst",
}

# ── STEP 3: Things to remove entirely ─────────────────────────
# These are doctor findings, not patient symptoms
REMOVE_THESE = {
    "st segment elevation", "st segment depression", "t wave inverted",
    "left atrial hypertrophy", "jugular venous distention", "sinus rhythm",
    "pansystolic murmur", "systolic murmur", "systolic ejection murmur",
    "hyperkalemia", "hyponatremia", "transaminitis", "hematocrit decreased",
    "apyrexial", "hemodynamically stable", "consciousness clear",
    "hypocalcemia result", "hypoalbuminemia", "monoclonal", "hypoproteinemia",
    "hypokalemia", "presence of q wave", "cardiomegaly", "splenomegaly",
    "hepatomegaly", "hepatosplenomegaly", "r wave feature", "qt interval prolonged",
    "pulsus paradoxus", "orthostasis", "hypotension", "nonsmoker",
    "patient non compliance", "bedridden, bedridden", "wheelchair bound",
    "has religious belief", "homelessness", "gravida 0", "para 1", "para 2",
    "breech presentation", "spontaneous rupture of membranes", "primigravida",
    "estrogen use", "rhd positive", "asymptomatic", "no status change",
    "hemodynamically stable", "tumor cell invasion", "metastatic lesion",
    "decreased translucency", "breath sounds decreased", "mediastinal shift",
    " ", "",
}

# ── MAIN CLEANING FUNCTION ────────────────────────────────────
def clean_columbia(raw, disease_fixes, symptom_map, remove_set):
    cleaned = {}

    for _, row in df.iterrows():
        disease = row["disease"]
        symptoms = row["symptom"]
        symptoms = symptoms[0].split(",")
        # Fix disease name
        disease_clean = disease_fixes.get(disease, disease).strip().lower()

        seen       = set()
        clean_syms = []

        for sym in symptoms:
            sym = sym.strip().lower()

            # Remove empty or doctor-only findings
            if not sym or sym in remove_set:
                continue

            # Normalize to plain English
            normalized = symptom_map.get(sym, sym)

            # Clean formatting
            normalized = (normalized
                .replace(" ", "_")
                .replace(",", "")
                .replace("-", "_")
                .strip("_")
            )

            # Skip very short tokens (likely noise)
            if len(normalized) < 3:
                continue

            # Deduplicate
            if normalized not in seen:
                seen.add(normalized)
                clean_syms.append(normalized)

        if clean_syms:
            cleaned[disease_clean] = clean_syms

    return cleaned


cleaned = clean_columbia(raw, DISEASE_NAME_FIXES, SYMPTOM_NORMALIZER, REMOVE_THESE)

# ── SHOW RESULTS ──────────────────────────────────────────────
print(f"Diseases after cleaning : {len(cleaned)}")
print(f"\nSample output:")
for disease, syms in list(cleaned.items())[:3]:
    print(f"\n  {disease}")
    print(f"  {syms}")

# ── SAVE ──────────────────────────────────────────────────────
with open("columbia_cleaned.json", "w") as f:
    json.dump(cleaned, f, indent=2)

print("\nSaved: columbia_cleaned.json")
# ```

# ---

# ## Your Homework For This

# Run the script and tell me:
# ```
# 1. How many diseases before cleaning?
# 2. How many diseases after cleaning?
# 3. Paste the "Sample output" it prints
#    (first 3 diseases and their cleaned symptoms)