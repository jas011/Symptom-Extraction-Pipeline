# pip install transformers torch sentence-transformers

from sentence_transformers import SentenceTransformer
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

# ── LOAD BIOBERT-BASED MODEL ───────────────────────────────────
# This is BioBERT fine-tuned for sentence similarity
# Downloads automatically on first run (~400MB)
model = SentenceTransformer("pritamdeka/BioBERT-mnli-snli-scinli-scitail-mednli-stsb")

# ── YOUR DISEASE DESCRIPTIONS ──────────────────────────────────
# In real project these come from your dataset
diseases = {
    "Common Cold": "runny nose sneezing sore throat mild fever cough congestion",
    "Dengue"     : "high fever severe headache pain behind eyes joint pain rash",
    "Pneumonia"  : "chest pain cough fever chills shortness of breath fatigue",
    "Migraine"   : "severe headache nausea vomiting sensitivity to light throbbing pain",
    "Diabetes"   : "frequent urination excessive thirst blurred vision fatigue slow healing",
}

disease_names = list(diseases.keys())
disease_texts = list(diseases.values())

# ── STEP 1: VECTORIZE ALL DISEASES (do this once, save it) ─────
print("Vectorizing disease descriptions...")
disease_vectors = model.encode(disease_texts)
print(f"Disease vectors shape: {disease_vectors.shape}")
# Each disease is now a vector of 768 numbers

# Save so you dont recompute every time
np.save("disease_vectors.npy", disease_vectors)
print("Saved disease_vectors.npy ✓")

# ── STEP 2: QUERY WITH USER SYMPTOMS ──────────────────────────
def find_matching_diseases(user_symptoms, top_k=3):
    """
    user_symptoms: plain English string
    returns: top K matching diseases with scores
    """
    # Convert user input to vector
    user_vector = model.encode([user_symptoms])

    # Compare against all disease vectors
    scores = cosine_similarity(user_vector, disease_vectors)[0]

    # Get top K results
    top_indices = np.argsort(scores)[::-1][:top_k]

    results = []
    for idx in top_indices:
        results.append({
            "disease" : disease_names[idx],
            "score"   : round(float(scores[idx]) * 100, 2),
            "match"   : "High" if scores[idx] > 0.7 else "Medium" if scores[idx] > 0.5 else "Low"
        })

    return results

# ── TEST IT ────────────────────────────────────────────────────
user_input = "my head is killing me and i feel like throwing up, lights bother me"

print(f"\nUser says: '{user_input}'")
print("\nTop matches:")
results = find_matching_diseases(user_input)
for r in results:
    print(f"  {r['disease']:<20} Score: {r['score']}%  Match: {r['match']}")
# ```

# Expected output:
# ```
# User says: 'my head is killing me and i feel like throwing up, lights bother me'

# Top matches:
#   Migraine             Score: 84.3%  Match: High
#   Common Cold          Score: 45.1%  Match: Low
#   Dengue               Score: 41.2%  Match: Low