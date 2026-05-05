"""
FIXED Symptom Predictor
========================
Changes from previous version:
  1. Compares input against EVERY symptom, not just centroids
  2. Higher threshold (0.75) before accepting a match
  3. Returns "no match" clearly instead of a wrong answer

Usage:
    python predict_symptom.py "stomach ache"
    python predict_symptom.py "loose stool"
"""

import sys
import pickle
import warnings
warnings.filterwarnings("ignore")

import numpy as np

PICKLE_FILE  = "symptom_clusters.pkl"
MODEL_NAME   = "cambridgeltl/SapBERT-from-PubMedBERT-fulltext"

# ── Thresholds ────────────────────────────────────────────────────────────────
STRONG_MATCH    = 0.92   # almost certainly a synonym
GOOD_MATCH      = 0.80   # likely the same concept
WEAK_MATCH      = 0.70   # possibly related
NO_MATCH_BELOW  = 0.70   # below this → reject entirely


# ─────────────────────────────────────────────────────────────────────────────
# Load model
# ─────────────────────────────────────────────────────────────────────────────

def load_model():
    from transformers import AutoTokenizer, AutoModel
    import torch
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model     = AutoModel.from_pretrained(MODEL_NAME)
    model.eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model  = model.to(device)
    return tokenizer, model, device


def embed_one(text, tokenizer, model, device):
    """Embed a single symptom string → L2-normalised vector (768,)"""
    import torch
    encoded = tokenizer(
        [text], padding=True, truncation=True,
        max_length=64, return_tensors="pt"
    ).to(device)
    with torch.no_grad():
        output = model(**encoded)
    vec   = output.last_hidden_state[:, 0, :].cpu().numpy()[0]
    vec   = vec / (np.linalg.norm(vec) + 1e-9)
    return vec


# ─────────────────────────────────────────────────────────────────────────────
# TWO-STAGE matching
# ─────────────────────────────────────────────────────────────────────────────
#
# Stage 1 — compare input against every INDIVIDUAL symptom embedding
#           (more accurate than centroid comparison)
#
# Stage 2 — look up which cluster that best-matching symptom belongs to
#           → return that cluster's canonical + synonyms
#

def predict(input_symptom: str, tokenizer, model, device):

    # ── Load saved data ───────────────────────────────────────────────────────
    print(f"⏳ Loading clusters …")
    with open(PICKLE_FILE, "rb") as f:
        payload = pickle.load(f)

    clusters   = payload["clusters"]    # list of cluster dicts
    symptoms   = payload["symptoms"]    # list of all symptom strings
    embeddings = payload["embeddings"]  # (N, 768) all symptom vectors

    # Build a lookup: symptom string → which cluster it belongs to
    symptom_to_cluster = {}
    for cluster in clusters:
        for member in cluster["members"]:
            symptom_to_cluster[member] = cluster

    # ── Embed input ───────────────────────────────────────────────────────────
    
    input_clean = input_symptom.strip().lower()
    input_vec   = embed_one(input_clean, tokenizer, model, device)

    # ── Stage 1: compare against every individual symptom ────────────────────
    #
    # sims shape = (N,)  one score per symptom
    # This is more accurate than centroid because centroids lose detail
    #
    sims          = embeddings @ input_vec          # dot product = cosine sim
    best_sym_idx  = int(np.argmax(sims))
    best_sym_score= float(sims[best_sym_idx])
    best_symptom  = symptoms[best_sym_idx]

    # Top 5 individual matches (for display)
    top5_idx = np.argsort(sims)[::-1][:5]

    # ── Stage 2: look up cluster of best-matching symptom ─────────────────────
    matched_cluster = symptom_to_cluster.get(best_symptom)

    # ── Print result ──────────────────────────────────────────────────────────
    print(f"\n{'─'*55}")
    print(f"  Input symptom   : {input_symptom}")
    print(f"{'─'*55}")

    if best_sym_score < NO_MATCH_BELOW:
        # ── No match ─────────────────────────────────────────────────────────
        print(f"  ❌ No match found")
        print(f"     Best score was only {best_sym_score:.3f} — too low to trust")
        print(f"     This symptom may be genuinely new / not in your dataset")

    else:
        # ── Match found ───────────────────────────────────────────────────────

        # Confidence label
        if   best_sym_score >= STRONG_MATCH: confidence = "very high ✅✅"
        elif best_sym_score >= GOOD_MATCH:   confidence = "good ✅"
        else:                                confidence = "moderate ⚠️  — verify manually"

        print(f"  📊 Similarity score    : {best_sym_score:.3f}  ({confidence})")
        print(f"  🔗 Closest symptom     : {best_symptom}")

        if matched_cluster:
            print(f"  ✅ Canonical symptom   : {matched_cluster['canonical']}")
            print(f"\n  📋 All synonyms in this cluster:")
            if matched_cluster["synonyms"]:
                for syn in matched_cluster["synonyms"]:
                    marker = " ◀ best match" if syn == best_symptom else ""
                    print(f"       └─ {syn}{marker}")
            else:
                print(f"       (singleton — no synonyms)")

    # ── Top 5 individual symptom matches ──────────────────────────────────────
    # print(f"\n  🔍 Top 5 closest individual symptoms:")
    # for rank, idx in enumerate(top5_idx, 1):
    #     sym   = symptoms[idx]
    #     score = float(sims[idx])
    #     clus  = symptom_to_cluster.get(sym)
    #     canon = clus["canonical"] if clus else "—"
    #     print(f"    {rank}. {sym:35s}  score: {score:.3f}  → canonical: {canon}")

    # print(f"{'─'*55}\n")

    # print( {
    #     "input"           : input_symptom,
    #     "best_match"      : best_symptom,
    #     "similarity_score": round(best_sym_score, 4),
    #     "canonical"       : matched_cluster["canonical"] if matched_cluster and best_sym_score >= NO_MATCH_BELOW else None,
    #     "synonyms"        : matched_cluster["synonyms"]  if matched_cluster and best_sym_score >= NO_MATCH_BELOW else [],
    # })
    
    return matched_cluster["canonical"] if matched_cluster and best_sym_score >= NO_MATCH_BELOW else None


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print('Usage: python predict_symptom.py "stomach ache"')
    else:
        symptom = " ".join(sys.argv[1:])
        tokenizer, model, device = load_model()
        predict(symptom,tokenizer, model, device)