"""
================================================
CHATGPT API SYMPTOM FINDER
================================================
INSTALL:
  pip install openai pandas tqdm

GET FREE API KEY:
  https://platform.openai.com
  Sign up → API Keys → Create Key
  Free tier gives $5 credits

RUN:
  python chatgpt_symptom_finder.py
================================================
"""

import re
import json
import time
import pandas as pd
from tqdm import tqdm
from collections import Counter
from openai import OpenAI


# ════════════════════════════════════════════════════════════════
# CONFIG
# ════════════════════════════════════════════════════════════════

API_KEY          = ""   # ← paste your key
MODEL            = "gpt-4o-mini"                # cheapest + fast model
MIN_SYMPTOM_FREQ = 2
SLEEP_BETWEEN    = 0.3   # seconds between calls

# ════════════════════════════════════════════════════════════════
# COST REFERENCE
# ════════════════════════════════════════════════════════════════
# gpt-4o-mini  : $0.15 per 1M input tokens  (cheapest)
# gpt-4o       : $2.50 per 1M input tokens  (more accurate)
#
# For 687 rows (~200 tokens each):
#   gpt-4o-mini → ~$0.02 total  (nearly free)
#   gpt-4o      → ~$0.34 total  (still cheap)
#
# Recommendation: start with gpt-4o-mini
#                 switch to gpt-4o only if quality is poor


# ════════════════════════════════════════════════════════════════
# STEP 1 — INIT OPENAI CLIENT
# ════════════════════════════════════════════════════════════════

def load_openai():
    print("Initializing OpenAI client...")

    client = OpenAI(api_key=API_KEY)

    # Quick connection test
    print("Testing connection...")
    try:
        test = client.chat.completions.create(
            model      = MODEL,
            max_tokens = 10,
            messages   = [{"role": "user", "content": "hi"}]
        )
        print(f"Connection test passed ✓")
        print(f"Model : {MODEL}\n")
    except Exception as e:
        print(f"Connection test FAILED: {e}")
        print("\nPossible reasons:")
        print("  1. Invalid API key")
        print("  2. No credits on account")
        print("  3. Wrong model name")
        exit()

    return client


# ════════════════════════════════════════════════════════════════
# STEP 2 — TEXT CLEANING
# Same as BioBERT and Claude versions
# ════════════════════════════════════════════════════════════════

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
    t = t.replace("\\r\\n", "\n").replace("\\r", "\n").replace("\\n", "\n")
    t = t.replace("\r\n",   "\n").replace("\r",  "\n")
    t = re.sub(r'([a-z])([A-Z])', r'\1 \2', t)
    t = re.sub(r'\.([A-Za-z])',   r'. \1',  t)
    t = t.replace(";", ".")
    t = re.sub(r'[ \t]+', ' ', t)
    t = re.sub(r'\n+',    '\n', t)
    return t.strip()


def remove_noise(text: str) -> str:
    for pattern in NOISE_PATTERNS:
        text = re.sub(pattern, " ", text, flags=re.IGNORECASE)
    return text.strip()


# ════════════════════════════════════════════════════════════════
# STEP 3 — PROMPT
# GPT follows instructions very well so keep prompt clear
# ════════════════════════════════════════════════════════════════

SYSTEM_PROMPT = """
You are a medical symptom extractor.
Your only job is to extract medical symptoms from text.

Rules:
1. Return ONLY a valid JSON array of strings
2. Each symptom must be 2 to 5 words maximum
3. Normalize to standard terms:
     "feelings of fast heartbeat"  → "palpitations"
     "high temperature"            → "fever"
     "diarrhoea"                   → "diarrhea"
     "difficulty breathing"        → "shortness of breath"
     "loss of smell"               → "anosmia"
4. Remove all explanations, durations, locations, causes
5. Remove disease subtype descriptions
6. Remove treatment or medication information
7. No duplicates in the list
8. Return ONLY the JSON array
   No markdown, no backticks, no extra text

Example output:
["chest pain", "fatigue", "dizziness", "shortness of breath"]
"""


def build_prompt(disease: str, text: str) -> str:
    return f"""Disease: {disease}

Text:
{text}

Return only the JSON array of symptoms."""


# ════════════════════════════════════════════════════════════════
# STEP 4 — CALL OPENAI API FOR ONE ROW
# ════════════════════════════════════════════════════════════════

def extract_with_gpt(disease: str, raw_text: str, client) -> list:
    """
    Send one disease row to GPT.
    Returns clean list of symptom strings.
    """
    text = clean_text(raw_text)
    text = remove_noise(text)

    if not text:
        return []

    # Truncate if very long
    if len(text) > 2000:
        text = text[:2000] + "..."

    prompt = build_prompt(disease, text)

    # First attempt
    try:
        response = client.chat.completions.create(
            model       = MODEL,
            max_tokens  = 300,
            temperature = 0,        # 0 = deterministic, consistent output
            messages    = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": prompt}
            ]
        )

        raw_output = response.choices[0].message.content.strip()
        return parse_response(raw_output)

    except Exception as e:
        error_str = str(e)

        # Rate limit — wait and retry
        if "rate_limit" in error_str.lower() or "429" in error_str:
            print(f"  Rate limit — waiting 15 seconds...")
            time.sleep(15)
            try:
                response = client.chat.completions.create(
                    model       = MODEL,
                    max_tokens  = 300,
                    temperature = 0,
                    messages    = [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user",   "content": prompt}
                    ]
                )
                raw_output = response.choices[0].message.content.strip()
                return parse_response(raw_output)
            except Exception as retry_e:
                print(f"  Retry failed: {str(retry_e)[:60]}")
                return []

        # Quota exceeded
        elif "quota" in error_str.lower() or "billing" in error_str.lower():
            print("\nERROR: API quota exceeded or billing issue")
            print("Check: https://platform.openai.com/usage")
            exit()

        else:
            print(f"  API error [{disease}]: {error_str[:80]}")
            return []


def parse_response(raw: str) -> list:
    """
    Parse GPT JSON response into Python list.
    Handles cases where GPT adds extra formatting.
    """
    if not raw:
        return []

    # Remove markdown code blocks if present
    raw = re.sub(r'```json\s*', '', raw)
    raw = re.sub(r'```\s*',     '', raw)
    raw = raw.strip()

    # Direct parse
    try:
        result = json.loads(raw)
        if isinstance(result, list):
            return [str(s).strip().lower() for s in result if s]
    except json.JSONDecodeError:
        pass

    # Find array inside text
    match = re.search(r'\[.*?\]', raw, re.DOTALL)
    if match:
        try:
            result = json.loads(match.group())
            if isinstance(result, list):
                return [str(s).strip().lower() for s in result if s]
        except:
            pass

    # Extract quoted strings as last resort
    items = re.findall(r'"([^"]+)"', raw)
    if items:
        return [s.strip().lower() for s in items if len(s) > 2]

    print(f"  Parse failed: {raw[:80]}")
    return []


# ════════════════════════════════════════════════════════════════
# STEP 5 — NORMALIZATION
# Same map as BioBERT and Claude versions
# Keeps all 3 scripts consistent for comparison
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
    # Respiratory
    "shortness of breath"          : "shortness_of_breath",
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
    # Neurological
    "headache"                     : "headache",
    "dizziness"                    : "dizziness",
    "lightheadedness"              : "lightheadedness",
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
    "skin bumps"                   : "skin_bumps",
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


def normalize(raw: str) -> str | None:
    term = raw.lower().strip()
    term = re.sub(r'[^\w\s_]', '', term).strip()
    if not term or len(term) < 3:
        return None
    if term in SYNONYM_MAP:
        return SYNONYM_MAP[term]
    for key, value in SYNONYM_MAP.items():
        if key in term:
            return value
    return re.sub(r'\s+', '_', term).strip('_') or None


def normalize_list(symptoms: list) -> list:
    seen, result = set(), []
    for s in symptoms:
        norm = normalize(s)
        if norm and norm not in seen:
            seen.add(norm)
            result.append(norm)
    return result


# ════════════════════════════════════════════════════════════════
# STEP 6 — PROCESS FULL DATASET
# ════════════════════════════════════════════════════════════════

def process_dataset(input_csv, output_csv, disease_col, symptoms_col, client):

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

    # Cost estimate
    total_chars  = df_valid[symptoms_col].astype(str).str.len().sum()
    est_tokens   = total_chars // 4
    est_cost_usd = (est_tokens / 1_000_000) * 0.15
    print(f"Estimated tokens : ~{est_tokens:,}")
    print(f"Estimated cost   : ~${est_cost_usd:.4f} USD (gpt-4o-mini)\n")

    confirm = input("Continue? (yes/no): ")
    if confirm.lower() != "yes":
        print("Cancelled.")
        exit()

    results = []
    for _, row in tqdm(df_valid.iterrows(), total=len(df_valid), desc="GPT"):
        disease  = str(row[disease_col])
        raw_text = str(row[symptoms_col])

        raw_syms = extract_with_gpt(disease, raw_text, client)
        symptoms = normalize_list(raw_syms)
        results.append(symptoms)

        time.sleep(SLEEP_BETWEEN)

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
# STEP 7 — BUILD SCHEMA 1
# ════════════════════════════════════════════════════════════════

def build_schema1(df, disease_col):

    print("\n" + "="*50)
    print("BUILDING SCHEMA 1")
    print("="*50)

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

    print(f"Unique symptoms found : {len(counts)}")
    print(f"Master list (2+ dis.) : {len(master)}")

    print("\nTop 20 symptoms:")
    for sym, cnt in counts.most_common(20):
        if sym in master:
            print(f"  {sym:<35} {cnt} diseases")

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
    cols    = [c for c in schema1.columns if c != "Disease"] + ["Disease"]
    schema1 = schema1[cols]

    print(f"\nFinal shape : {schema1.shape}")
    schema1.to_csv("schema1_gpt.csv", index=False)
    print("Saved: schema1_gpt.csv ✓")

    with open("master_symptoms_gpt.json", "w") as f:
        json.dump(master, f, indent=2)
    print("Saved: master_symptoms_gpt.json ✓")

    return schema1


# ════════════════════════════════════════════════════════════════
# COMPARE ALL 3 — BioBERT vs Claude vs GPT
# ════════════════════════════════════════════════════════════════

def compare_all(disease_col="disease"):
    """
    Run after all 3 scripts complete.
    Compares symptom overlap between all approaches.
    """
    import os

    files = {
        "BioBERT" : "extracted_symptoms.csv",
        "Claude"  : "extracted_symptoms_claude.csv",
        "GPT"     : "extracted_symptoms_gpt.csv"
    }

    # Only compare files that exist
    available = {k: v for k, v in files.items() if os.path.exists(v)}

    if len(available) < 2:
        print("Need at least 2 output files to compare.")
        return

    print("\n" + "="*50)
    print("3-WAY COMPARISON")
    print("="*50)

    dfs = {}
    for name, path in available.items():
        df = pd.read_csv(path)
        dfs[name] = df
        print(f"Loaded {name}: {len(df)} rows")

    # Merge all on disease name
    merged = None
    for name, df in dfs.items():
        subset = df[[disease_col, "extracted_symptoms"]].copy()
        subset = subset.rename(columns={"extracted_symptoms": f"syms_{name}"})
        if merged is None:
            merged = subset
        else:
            merged = pd.merge(merged, subset, on=disease_col, how="inner")

    def to_set(val):
        if isinstance(val, list):
            return set(val)
        try:
            return set(json.loads(str(val).replace("'", '"')))
        except:
            return set()

    def jaccard(a, b):
        if not a and not b:
            return 1.0
        if not a or not b:
            return 0.0
        return len(a & b) / len(a | b)

    names = list(dfs.keys())
    print("\nPairwise Jaccard Similarity (avg across all diseases):")

    for i in range(len(names)):
        for j in range(i+1, len(names)):
            n1, n2 = names[i], names[j]
            if f"syms_{n1}" not in merged.columns:
                continue
            if f"syms_{n2}" not in merged.columns:
                continue

            scores = []
            for _, row in merged.iterrows():
                s1 = to_set(row[f"syms_{n1}"])
                s2 = to_set(row[f"syms_{n2}"])
                scores.append(jaccard(s1, s2))

            avg = sum(scores) / len(scores) if scores else 0
            print(f"  {n1:<10} vs {n2:<10} : {avg:.3f}", end="  ")

            if avg >= 0.75:
                print("✓ High agreement")
            elif avg >= 0.50:
                print("~ Medium agreement")
            else:
                print("⚠ Low agreement")

    print("\n" + "─"*50)
    print("RECOMMENDATION:")
    print("  High agreement  → use BioBERT (free, no API needed)")
    print("  Medium          → use BioBERT + API for complex sentences")
    print("  Low agreement   → use API for full extraction")


# ════════════════════════════════════════════════════════════════
# TEST — 3 examples before full run
# ════════════════════════════════════════════════════════════════

def run_test(client):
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
            "text"    : "painful lump under the skin that persists for weeks. Leaking bumps or sores that drain pus. Blackheads in pitted areas of skin."
        },
        {
            "disease" : "Common Cold",
            "text"    : "Runny nose.\r\nSore throat.\r\nCough.\r\nCongestion.\r\nMild headache.\r\nSneezing.\r\nLow-grade fever."
        }
    ]

    all_ok = True
    for t in tests:
        raw  = extract_with_gpt(t["disease"], t["text"], client)
        syms = normalize_list(raw)
        status = "✓" if len(syms) >= 3 else "⚠ LOW"

        print(f"\n  {t['disease']}")
        print(f"  Raw from GPT    : {raw}")
        print(f"  After normalize : {syms}")
        print(f"  Count : {len(syms)} {status}")

        if len(syms) < 3:
            all_ok = False

        time.sleep(SLEEP_BETWEEN)

    print("\n" + "="*50)
    print("Tests passed ✓" if all_ok else "⚠ Check warnings above")
    return all_ok


# ════════════════════════════════════════════════════════════════
# MAIN
# ════════════════════════════════════════════════════════════════

if __name__ == "__main__":

    INPUT_CSV    = "./mayo/mayoclinic.csv"
    OUTPUT_CSV   = "./mayo/extracted_symptoms.csv"
    DISEASE_COL  = "disease"
    SYMPTOMS_COL = "Symptoms"

    # 1. Init client
    client = load_openai()

    # 2. Test first
    passed = run_test(client)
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
        client       = client
    )

    if df_out is None:
        exit()

    # 4. Build Schema 1
    schema1 = build_schema1(df_out, disease_col=DISEASE_COL)

    # 5. Compare all 3 approaches
    compare_all(disease_col=DISEASE_COL)

    print("\nDONE")
    print("Files: extracted_symptoms_gpt.csv | schema1_gpt.csv")
    print("       master_symptoms_gpt.json   | comparison_report.csv")