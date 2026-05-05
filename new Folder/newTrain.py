import json
import joblib
import numpy as np
import pandas as pd

# ── LOAD YOUR TRAINED MODEL ───────────────────────────────────
model    = joblib.load("model.pkl")
le       = joblib.load("le.pkl")
features = json.load(open("symptoms.json"))

# ── TEST CASES ────────────────────────────────────────────────
TEST_CASES = [

    # ── TYPE 1: EASY ─────────────────────────────────────────
    {
        "type"      : "EASY",
        "patient"   : "Classic flu",
        "symptoms"  : ["fever", "cough", "fatigue", "headache", "chills"],
        "expect_top1": "Influenza",
    },
    {
        "type"      : "EASY",
        "patient"   : "Diabetic warning signs",
        "symptoms"  : ["frequent_urination", "excessive_thirst", "weight_loss", "fatigue"],
        "expect_top1": "Diabetes",
    },
    {
        "type"      : "EASY",
        "patient"   : "Stroke symptoms",
        "symptoms"  : ["slurred_speech", "facial_weakness", "paralysis_one_side", "weakness"],
        "expect_top1": "Stroke",
    },
    {
        "type"      : "EASY",
        "patient"   : "Classic asthma",
        "symptoms"  : ["wheezing", "shortness_of_breath", "cough", "chest_tightness"],
        "expect_top1": "Asthma",
    },

    # ── TYPE 2: MEDIUM ────────────────────────────────────────
    {
        "type"      : "MEDIUM",
        "patient"   : "Chest pain could be many things",
        "symptoms"  : ["chest_pain", "shortness_of_breath", "excessive_sweating"],
        "expect_top3": ["Myocardial Infarction", "Coronary Heart Disease", "Angina"],
    },
    {
        "type"      : "MEDIUM",
        "patient"   : "Psychiatric overlap",
        "symptoms"  : ["auditory_hallucinations", "suicidal_thoughts", "agitation"],
        "expect_top3": ["Depression", "Schizophrenia", "Bipolar Disorder"],
    },
    {
        "type"      : "MEDIUM",
        "patient"   : "Respiratory infection unclear",
        "symptoms"  : ["cough", "fever", "chills", "abnormal_breath_sounds"],
        "expect_top3": ["Pneumonia", "Influenza", "Bronchitis"],
    },
    {
        "type"      : "MEDIUM",
        "patient"   : "Abdominal pain multiple causes",
        "symptoms"  : ["abdominal_pain", "nausea", "vomiting", "fever"],
        "expect_top3": ["Pancreatitis", "Gastroenteritis", "Appendicitis"],
    },

    # ── TYPE 3: HARD (model should be uncertain) ─────────────
    {
        "type"      : "HARD",
        "patient"   : "Only headache",
        "symptoms"  : ["headache"],
        "expect"    : "LOW CONFIDENCE — spread across many diseases",
    },
    {
        "type"      : "HARD",
        "patient"   : "Only fatigue",
        "symptoms"  : ["fatigue"],
        "expect"    : "LOW CONFIDENCE — spread across many diseases",
    },
    {
        "type"      : "HARD",
        "patient"   : "Only pain",
        "symptoms"  : ["pain"],
        "expect"    : "LOW CONFIDENCE — spread across many diseases",
    },
]

# ── PREDICTION FUNCTION ───────────────────────────────────────
def predict(symptoms: list, top_k: int = 3):
    """
    Takes a list of symptom names.
    Returns top_k predictions with confidence scores.
    """
    # Build a row of all zeros
    row = {f: 0 for f in features}

    matched   = []
    unmatched = []

    for sym in symptoms:
        sym_clean = sym.strip().lower().replace(" ", "_")
        if sym_clean in row:
            row[sym_clean] = 1
            matched.append(sym_clean)
        else:
            unmatched.append(sym_clean)

    if unmatched:
        print(f"    ⚠  Not in feature list: {unmatched}")

    X     = pd.DataFrame([row])
    proba = model.predict_proba(X)[0]

    top_idx = np.argsort(proba)[::-1][:top_k]
    results = [
        {
            "rank"    : i + 1,
            "disease" : le.inverse_transform([idx])[0],
            "confidence": round(proba[idx] * 100, 1),
        }
        for i, idx in enumerate(top_idx)
    ]
    return results, matched


# ── RUN ALL TESTS ─────────────────────────────────────────────
print("=" * 60)
print("  DIAGNOSTIC SYSTEM — TEST RESULTS")
print("=" * 60)

passed = 0
failed = 0
total  = len(TEST_CASES)

for tc in TEST_CASES:
    print(f"\n[{tc['type']}] {tc['patient']}")
    print(f"  Symptoms : {tc['symptoms']}")

    results, matched = predict(tc["symptoms"])

    print(f"  Matched  : {matched}")
    print(f"  Top 3 predictions:")
    for r in results:
        bar = "█" * int(r["confidence"] / 5)
        print(f"    {r['rank']}. {r['disease']:<45} {r['confidence']:5.1f}%  {bar}")

    # Check result
    top1_name    = results[0]["disease"].lower()
    top1_conf    = results[0]["confidence"]
    top3_names   = [r["disease"].lower() for r in results]

    if tc["type"] == "EASY":
        expected = tc["expect_top1"].lower()
        if expected in top1_name or top1_name in expected:
            print(f"  ✅ PASS — correct disease is top prediction")
            passed += 1
        else:
            print(f"  ❌ FAIL — expected '{tc['expect_top1']}', got '{results[0]['disease']}'")
            failed += 1

    elif tc["type"] == "MEDIUM":
        expected_any = [e.lower() for e in tc["expect_top3"]]
        found = any(
            any(e in name or name in e for e in expected_any)
            for name in top3_names
        )
        if found:
            print(f"  ✅ PASS — expected disease found in top 3")
            passed += 1
        else:
            print(f"  ❌ FAIL — expected one of {tc['expect_top3']}")
            failed += 1

    elif tc["type"] == "HARD":
        if top1_conf < 40:
            print(f"  ✅ PASS — model is appropriately uncertain ({top1_conf}%)")
            passed += 1
        else:
            print(f"  ⚠  CONCERN — model is overconfident ({top1_conf}%) on vague input")
            failed += 1

# ── SUMMARY ───────────────────────────────────────────────────
print(f"\n{'=' * 60}")
print(f"  RESULTS: {passed}/{total} passed")
print(f"  Easy    tests: check top-1 correct")
print(f"  Medium  tests: check correct in top-3")
print(f"  Hard    tests: check model is uncertain (<40% confidence)")
print(f"{'=' * 60}")
# ```

# ---

# ## What To Send Me After Running
# ```
# For each test case, copy the output and tell me:

# 1. How many passed out of 11?

# 2. Which EASY cases failed?
#    These are the most important failures.

# 3. For the HARD cases — what confidence did the 
#    model give for "only headache"?
#    Should be low. If it's high, we have a problem.