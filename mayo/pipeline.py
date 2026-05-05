"""
================================================
BIOBERT SYMPTOM FINDER
================================================
INSTALL:
  pip install transformers torch pandas nltk tqdm

RUN:
  python biobert_symptom_finder.py
================================================
"""

import re
import json
import nltk
import pandas as pd
from tqdm import tqdm
from collections import Counter
from transformers import (
    pipeline,
    AutoTokenizer,
    AutoModelForTokenClassification
)

nltk.download("stopwords", quiet=True)
nltk.download("punkt",     quiet=True)
from nltk.corpus import stopwords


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


# ════════════════════════════════════════════════════════════════
# STEP 2 — TEXT CLEANING
# ════════════════════════════════════════════════════════════════

_BASE_STOPWORDS  = set(stopwords.words("english"))
MEDICAL_KEEP     = {
    "no", "not", "without", "only", "severe", "mild",
    "chronic", "acute", "sudden", "sharp", "burning",
    "upper", "lower", "left", "right", "both"
}
CUSTOM_STOPWORDS = _BASE_STOPWORDS - MEDICAL_KEEP

NOISE_PATTERNS = [
    r"symptoms of \w+",
    r"may include[:\s]",
    r"such as[:\s]",
    r"including[:\s]",
    r"for example[:\s]",
    r"in some cases[:\s]",
    r"you (may|might|can) (have|experience|feel|notice)",
    r"(occasional|persistent|permanent|long.standing)[^\n]*",
    r"(treatment|medicine|surgery|procedure)[^\n]*",
    r"(doctor|physician|specialist)[^\n]*",
    r"(called|known as|referred to as) \w+",
    r"\([\w\s]+\)",
]


def clean_text(raw: str) -> str:
    if not isinstance(raw, str) or not raw.strip():
        return ""

    t = raw
    t = re.sub(r'http\S+|https\S+|www\S+', '', t)
    t = t.replace("\\r\\n", "\n").replace("\\r", "\n").replace("\\n", "\n")
    t = t.replace("\r\n",   "\n").replace("\r",  "\n")
    t = re.sub(r'([a-z])([A-Z])', r'\1 \2', t)   # ofAFibmay → of AFib may
    t = re.sub(r'\.([A-Za-z])',   r'. \1',  t)   # pain.Dizziness → pain. Dizziness
    t = t.replace(";", ".")
    t = re.sub(r'[ \t]+', ' ', t)
    t = re.sub(r'\n+',    '\n', t)
    return t.strip()


def remove_noise(text: str) -> str:
    for pattern in NOISE_PATTERNS:
        text = re.sub(pattern, " ", text, flags=re.IGNORECASE)
    return text.strip()


# ════════════════════════════════════════════════════════════════
# STEP 3 — SENTENCE SPLITTING
# ════════════════════════════════════════════════════════════════

def split_sentences(text: str) -> list:
    raw = re.split(r'[\n.]+', text)
    sentences = []

    for s in raw:
        s = s.strip()
        if len(s) < 3:
            continue
        words = s.split()
        if len(words) > 40:
            # Long sentence — split on commas
            for part in s.split(","):
                part = part.strip()
                if 3 < len(part.split()) < 15:
                    sentences.append(part)
        else:
            sentences.append(s)

    return sentences


# ════════════════════════════════════════════════════════════════
# STEP 4 — TOKENIZATION + N-GRAMS
# ════════════════════════════════════════════════════════════════

def make_ngrams(sentence: str) -> dict:
    text   = sentence.lower()
    text   = re.sub(r'[^\w\s\-]', ' ', text)
    tokens = [t for t in text.split()
              if t not in CUSTOM_STOPWORDS and len(t) > 1]

    unigrams = tokens
    bigrams  = [f"{tokens[i]}_{tokens[i+1]}"
                for i in range(len(tokens) - 1)]
    trigrams = [f"{tokens[i]}_{tokens[i+1]}_{tokens[i+2]}"
                for i in range(len(tokens) - 2)]

    return {
        "original" : sentence,
        "unigrams" : unigrams,
        "bigrams"  : bigrams,
        "trigrams" : trigrams,
        "all"      : list(dict.fromkeys(unigrams + bigrams + trigrams))
    }


# ════════════════════════════════════════════════════════════════
# STEP 5 — BIOBERT NER
# ════════════════════════════════════════════════════════════════

SYMPTOM_LABELS = {"Sign_symptom", "Qualitative_concept"}


def run_ner(sentence: str, ner_model) -> list:
    if not sentence.strip():
        return []
    try:
        entities = ner_model(sentence)
        
    except Exception as e:
        print(f"  NER error: {str(e)[:50]}")
        return []

    found = []
    
    for ent in entities:
        label = ent.get("entity_group", "")
        word  = ent.get("word",         "").strip()
        score = ent.get("score",        0.0)

        if label not in SYMPTOM_LABELS:   continue
        if score  < CONFIDENCE_CUTOFF:    continue
        if len(word) < 2:                 continue

        found.append({"word": word.lower(), "confidence": round(score, 3)})

    return found


# ════════════════════════════════════════════════════════════════
# STEP 6 — SYNONYM NORMALIZATION MAP
# ════════════════════════════════════════════════════════════════

SYNONYM_MAP = {
    # Cardiac
    "palpitations"                 : "palpitations",
    "fast heartbeat"               : "palpitations",
    "rapid heartbeat"              : "palpitations",
    "fluttering heartbeat"         : "palpitations",
    "pounding heartbeat"           : "palpitations",
    "racing heart"                 : "palpitations",
    "irregular heartbeat"          : "irregular_heartbeat",
    "chest pain"                   : "chest_pain",
    "chest tightness"              : "chest_tightness",
    "chest pressure"               : "chest_tightness",
    # Respiratory
    "shortness of breath"          : "shortness_of_breath",
    "shortness_of_breath"          : "shortness_of_breath",
    "short of breath"              : "shortness_of_breath",
    "difficulty breathing"         : "shortness_of_breath",
    "dyspnea"                      : "shortness_of_breath",
    "breathlessness"               : "shortness_of_breath",
    "wheezing"                     : "wheezing",
    "cough"                        : "cough",
    "coughing"                     : "cough",
    # General
    "fatigue"                      : "fatigue",
    "tiredness"                    : "fatigue",
    "exhaustion"                   : "fatigue",
    "weakness"                     : "weakness",
    "fever"                        : "fever",
    "high temperature"             : "fever",
    "pyrexia"                      : "fever",
    "chills"                       : "chills",
    "night sweats"                 : "night_sweats",
    "weight loss"                  : "weight_loss",
    "weight gain"                  : "weight_gain",
    "loss of appetite"             : "loss_of_appetite",
    "poor appetite"                : "loss_of_appetite",
    "swollen lymph nodes"          : "swollen_lymph_nodes",
    "swollen glands"               : "swollen_lymph_nodes",
    # Neurological
    "headache"                     : "headache",
    "dizziness"                    : "dizziness",
    "lightheadedness"              : "lightheadedness",
    "light-headedness"             : "lightheadedness",
    "fainting"                     : "fainting",
    "syncope"                      : "fainting",
    "confusion"                    : "confusion",
    "memory loss"                  : "memory_loss",
    "seizures"                     : "seizures",
    "convulsions"                  : "seizures",
    "numbness"                     : "numbness",
    "tingling"                     : "tingling",
    "tremors"                      : "tremors",
    # GI
    "nausea"                       : "nausea",
    "vomiting"                     : "vomiting",
    "diarrhea"                     : "diarrhea",
    "diarrhoea"                    : "diarrhea",
    "constipation"                 : "constipation",
    "abdominal pain"               : "abdominal_pain",
    "stomach pain"                 : "abdominal_pain",
    "bloating"                     : "bloating",
    "heartburn"                    : "heartburn",
    "blood in stool"               : "blood_in_stool",
    # Skin
    "rash"                         : "rash",
    "itching"                      : "itching",
    "pruritus"                     : "itching",
    "swelling"                     : "swelling",
    "edema"                        : "swelling",
    "lump"                         : "lump",
    "painful lump"                 : "painful_lump",
    "bumps"                        : "skin_bumps",
    "blackheads"                   : "blackheads",
    "sores"                        : "sores",
    "jaundice"                     : "jaundice",
    "bruising"                     : "bruising",
    # Musculoskeletal
    "joint pain"                   : "joint_pain",
    "muscle pain"                  : "muscle_pain",
    "muscle aches"                 : "muscle_pain",
    "myalgia"                      : "muscle_pain",
    "back pain"                    : "back_pain",
    "neck pain"                    : "neck_pain",
    "stiffness"                    : "stiffness",
    # Eyes / ENT
    "blurred vision"               : "blurred_vision",
    "vision loss"                  : "vision_loss",
    "runny nose"                   : "runny_nose",
    "nasal congestion"             : "nasal_congestion",
    "stuffy nose"                  : "nasal_congestion",
    "sore throat"                  : "sore_throat",
    "ear pain"                     : "ear_pain",
    "hearing loss"                 : "hearing_loss",
    # Urinary
    "frequent urination"           : "frequent_urination",
    "painful urination"            : "painful_urination",
    "burning urination"            : "painful_urination",
    # Exercise
    "reduced ability to exercise"  : "reduced_exercise_tolerance",
    "exercise intolerance"         : "reduced_exercise_tolerance",
}

NOISE_SINGLES = {
    "the", "and", "but", "for", "are", "was", "may",
    "can", "has", "its", "this", "that", "with", "also",
    "more", "some", "than", "your", "their", "have"
}


def normalize(raw: str) -> str | None:
    term = raw.lower().strip()
    term = re.sub(r'[^\w\s_]', '', term).strip()

    if not term or len(term) < 3:
        return None

    # Exact match
    if term in SYNONYM_MAP:
        return SYNONYM_MAP[term]

    # Partial match
    for key, value in SYNONYM_MAP.items():
        if key in term:
            return value

    # Clean and return as new symptom
    term = re.sub(r'\s+', '_', term).strip('_')
    if term in NOISE_SINGLES:
        return None

    return term


# ════════════════════════════════════════════════════════════════
# STEP 7 — FULL PIPELINE FOR ONE ROW
# ════════════════════════════════════════════════════════════════

def extract_symptoms(raw_text: str, disease_name: str, ner_model) -> list:
    """
    Complete pipeline for one disease row.

    raw text → clean → sentences → n-grams + BioBERT
    → normalize → deduplicate → return symptom list
    """
    # Clean
    text = clean_text(raw_text)
    text = remove_noise(text)
    if not text:
        return []

    # Split sentences
    sentences = split_sentences(text)
    if not sentences:
        return []

    raw_found = []

    for sentence in sentences:

        # N-grams from this sentence
        ng = make_ngrams(sentence)

        # BioBERT NER on sentence
        entities = run_ner(sentence, ner_model)
        for ent in entities:
            raw_found.append(ent["word"])

        # Fast dictionary match on bigrams + trigrams
        for ngram in ng["bigrams"] + ng["trigrams"]:
            readable = ngram.replace("_", " ")
            if readable in SYNONYM_MAP:
                raw_found.append(readable)

    # Normalize all found terms
    normalized = []
    for term in raw_found:
        norm = normalize(term)
        if norm:
            normalized.append(norm)

    # Deduplicate — skip if term is the disease name itself
    seen          = set()
    unique        = []
    disease_lower = disease_name.lower()

    for sym in normalized:
        if sym in seen:
            continue
        if sym.replace("_", " ") in disease_lower:
            continue
        seen.add(sym)
        unique.append(sym)

    return unique


# ════════════════════════════════════════════════════════════════
# STEP 8 — PROCESS FULL DATASET
# ════════════════════════════════════════════════════════════════

def process_dataset(input_csv, output_csv, disease_col, symptoms_col, ner_model):

    print(f"Loading: {input_csv}")
    df = pd.read_csv(input_csv)
    print(f"Rows    : {len(df)}")
    print(f"Columns : {df.columns.tolist()}\n")

    missing = [c for c in [disease_col, symptoms_col] if c not in df.columns]
    if missing:
        print(f"ERROR — columns not found: {missing}")
        return None

    df_valid = df.dropna(subset=[symptoms_col]).copy()
    print(f"Valid rows : {len(df_valid)}")
    print(f"Skipped    : {len(df) - len(df_valid)}\n")

    results = []
    for _, row in tqdm(df_valid.iterrows(), total=len(df_valid), desc="Extracting"):
        symptoms = extract_symptoms(
            str(row[symptoms_col]),
            str(row[disease_col]),
            ner_model
        )
        results.append(symptoms)

    df_valid["extracted_symptoms"] = results
    df_valid["symptom_count"]      = df_valid["extracted_symptoms"].apply(len)

    # Report
    print("\n" + "="*50)
    print("EXTRACTION REPORT")
    print("="*50)
    print(f"Diseases processed    : {len(df_valid)}")
    print(f"Avg symptoms/disease  : {df_valid['symptom_count'].mean():.1f}")
    print(f"Diseases with 0 syms  : {(df_valid['symptom_count'] == 0).sum()}")
    print(f"Diseases with 3+ syms : {(df_valid['symptom_count'] >= 3).sum()}")
    print(f"Max symptoms          : {df_valid['symptom_count'].max()}")

    print("\nSample output:")
    for _, row in df_valid.head(5).iterrows():
        print(f"  {row[disease_col]:<30} → {row['extracted_symptoms'][:5]}")

    df_valid.to_csv(output_csv, index=False)
    print(f"\nSaved: {output_csv} ✓")
    return df_valid


# ════════════════════════════════════════════════════════════════
# STEP 9 — BUILD SCHEMA 1 ONE-HOT MATRIX
# ════════════════════════════════════════════════════════════════

def build_schema1(df, disease_col):

    print("\n" + "="*50)
    print("BUILDING SCHEMA 1")
    print("="*50)

    # Flatten all symptoms
    all_flat = []
    for sym_list in df["extracted_symptoms"]:
        if isinstance(sym_list, list):
            all_flat.extend(sym_list)
        elif isinstance(sym_list, str):
            try:
                all_flat.extend(json.loads(sym_list.replace("'", '"')))
            except:
                pass

    counts = Counter(all_flat)
    master = sorted([s for s, c in counts.items() if c >= MIN_SYMPTOM_FREQ])

    print(f"Unique symptoms found  : {len(counts)}")
    print(f"Master list (2+ dis.)  : {len(master)}")

    print("\nTop 20 symptoms:")
    for sym, cnt in counts.most_common(20):
        if sym in master:
            print(f"  {sym:<35} {cnt} diseases")

    # Build one-hot rows
    rows = []
    for _, row in df.iterrows():
        sym_list = row["extracted_symptoms"]
        if isinstance(sym_list, str):
            try:
                sym_list = json.loads(sym_list.replace("'", '"'))
            except:
                sym_list = []

        sym_set    = set(sym_list)
        onehot_row = {s: int(s in sym_set) for s in master}
        onehot_row["Disease"] = row[disease_col]
        rows.append(onehot_row)

    schema1 = pd.DataFrame(rows)

    # Disease column last
    cols    = [c for c in schema1.columns if c != "Disease"] + ["Disease"]
    schema1 = schema1[cols]

    print(f"\nFinal shape : {schema1.shape}")
    print(f"  {schema1.shape[0]} rows (diseases)")
    print(f"  {schema1.shape[1]-1} symptom columns")

    schema1.to_csv("schema1_onehot.csv", index=False)
    print("Saved: schema1_onehot.csv ✓")

    with open("master_symptoms12.json", "w") as f:
        json.dump(master, f, indent=2)
    print("Saved: master_symptoms.json ✓")

    return schema1


# ════════════════════════════════════════════════════════════════
# TEST — always run before full dataset
# ════════════════════════════════════════════════════════════════

def run_test(ner_model):
    print("\n" + "="*50)
    print("TEST — 3 EXAMPLES")
    print("="*50)

    tests = [
        {
            "disease" : "Atrial Fibrillation",
            "text"    : r"Symptoms ofAFibmay include:\r\nFeelings of a fast, fluttering or pounding heartbeat, called palpitations.\r\nChest pain.\r\nDizziness.\r\nFatigue.\r\nLightheadedness.\r\nReduced ability to exercise.\r\nShortness of breath.\r\nWeakness."
        },
        {
            "disease" : "Hidradenitis Suppurativa",
            "text"    : "Blackheads appear in small pitted areas of skin. painful lump under the skin that persists for weeks or months. Leaking bumps or sores that drain pus with an odor."
        },
        {
            "disease" : "Common Cold",
            "text"    : "Runny nose.\r\nSore throat.\r\nCough.\r\nCongestion.\r\nMild headache.\r\nSneezing.\r\nLow-grade fever.\r\nGenerally feeling unwell."
        }
    ]

    all_ok = True
    for t in tests:
        syms = extract_symptoms(t["text"], t["disease"], ner_model)
        status = "✓" if len(syms) >= 3 else "⚠ LOW"
        print(f"\n  {t['disease']}")
        print(f"  Found {len(syms)} symptoms {status}")
        print(f"  {syms}")
        if len(syms) < 3:
            all_ok = False

    print("\n" + "="*50)
    print("Tests passed ✓" if all_ok else "⚠ Some tests returned few symptoms")
    return all_ok


# ════════════════════════════════════════════════════════════════
# MAIN — change filenames here
# ════════════════════════════════════════════════════════════════

if __name__ == "__main__":

    INPUT_CSV    = "./mayo/mayoclinic.csv"
    OUTPUT_CSV   = "extracted_symptoms12.csv"
    DISEASE_COL  = "disease"
    SYMPTOMS_COL = "Symptoms"

    # 1. Load model
    ner_model = load_biobert()

    # 2. Test first
    passed = run_test(ner_model)
    if not passed:
        go = input("\nTests had warnings. Continue anyway? (yes/no): ")
        if go.lower() != "yes":
            exit()

    # 3. Process full dataset
    df_out = process_dataset(
        input_csv    = INPUT_CSV,
        output_csv   = OUTPUT_CSV,
        disease_col  = DISEASE_COL,
        symptoms_col = SYMPTOMS_COL,
        ner_model    = ner_model
    )

    if df_out is None:
        exit()

    # 4. Build Schema 1
    schema1 = build_schema1(df_out, disease_col=DISEASE_COL)

    print("\nDONE")
    print("Files: extracted_symptoms.csv | schema1_onehot.csv | master_symptoms.json")