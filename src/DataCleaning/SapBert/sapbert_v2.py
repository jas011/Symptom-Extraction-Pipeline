"""
SapBERT Symptom Clustering Pipeline
=====================================
PART 1 — Build clusters from features.csv and save to pickle
PART 2 — Predict which cluster a new input symptom belongs to

Usage:
    pip install transformers torch scikit-learn hdbscan pandas numpy tqdm

    # First run: builds and saves clusters
    python sapbert_pipeline.py --build

    # Predict a new symptom
    python sapbert_pipeline.py --predict "stomach ache"
"""

import argparse
import json
import pickle
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from tqdm import tqdm

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────


INPUT_CSV   = "./data/output/features.csv"            # ← change path if needed
PICKLE_FILE  = "symptom_clusters12.pkl"   # ← everything saved here
MODEL_NAME   = "cambridgeltl/SapBERT-from-PubMedBERT-fulltext"


# ─────────────────────────────────────────────────────────────────────────────
# SHARED: load SapBERT model
# ─────────────────────────────────────────────────────────────────────────────

def load_model():
    
    from transformers import AutoTokenizer, AutoModel
    import torch

    print(f"⏳ Loading SapBERT …")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model     = AutoModel.from_pretrained(MODEL_NAME)
    model.eval()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model  = model.to(device)
    print(f"   Running on: {device}")
    return tokenizer, model, device


def get_embeddings(texts, tokenizer, model, device, batch_size=64):
    """Return L2-normalised [CLS] embeddings for a list of texts."""
    import torch
    all_embeddings = []
    for i in tqdm(range(0, len(texts), batch_size), desc="Embedding"):
        batch   = texts[i : i + batch_size]
        encoded = tokenizer(
            batch, padding=True, truncation=True,
            max_length=64, return_tensors="pt"
        ).to(device)
    with torch.no_grad():
        output = model(**encoded)
        # [CLS] token representation
        cls_emb = output.last_hidden_state[:, 0, :]   # (B, 768)
        cls_emb = cls_emb.cpu().numpy()
        # L2-normalise so cosine similarity = dot product
        norms   = np.linalg.norm(cls_emb, axis=1, keepdims=True)
        cls_emb = cls_emb / np.maximum(norms, 1e-9)
        all_embeddings.append(cls_emb)
    return np.vstack(all_embeddings)
    


# ─────────────────────────────────────────────────────────────────────────────
# PART 1 — BUILD + SAVE CLUSTERS
# ─────────────────────────────────────────────────────────────────────────────

def build_and_save():

    # ── 1. Load symptoms ──────────────────────────────────────────────────────
    df           = pd.read_csv(INPUT_CSV)
    symptoms_raw = df["features"].dropna().tolist()
    symptoms     = [s.strip().lower() for s in symptoms_raw]
    symptoms     = [s for s in symptoms if s]
    symptoms     = list(dict.fromkeys(symptoms))
    print(f"✅ Loaded {len(symptoms)} unique symptoms")

    # ── 2. Embed ──────────────────────────────────────────────────────────────
    tokenizer, model, device = load_model()
    embeddings = get_embeddings(symptoms, tokenizer, model, device)
    print(f"✅ Embeddings shape: {embeddings.shape}")

    # ── 3. Cluster ────────────────────────────────────────────────────────────
    from sklearn.metrics.pairwise import cosine_similarity

    print("⏳ Computing distance matrix …")
    sim_matrix  = cosine_similarity(embeddings)
    dist_matrix = (1.0 - sim_matrix).clip(0, 2).astype(np.float64)  # ← add this

    try:
        import hdbscan
        print("⏳ Clustering with HDBSCAN …")
        clusterer = hdbscan.HDBSCAN(
        min_cluster_size  = 2,      # at least 2 symptoms per cluster
        min_samples       = 1,      # allow small clusters
        metric="precomputed",
        cluster_selection_epsilon = 0.15,   # ≈ cosine similarity > 0.85
    )
        labels = clusterer.fit_predict(dist_matrix)
    except ImportError:
        from sklearn.cluster import DBSCAN
        print("⏳ Clustering with DBSCAN …")
        clusterer = DBSCAN(eps=0.15, min_samples=2, metric="precomputed")
        labels    = clusterer.fit_predict(dist_matrix)

    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    print(f"✅ Found {n_clusters} clusters")

    # ── 4. Build cluster map ──────────────────────────────────────────────────
    from collections import defaultdict
    cluster_map = defaultdict(list)
    for symptom, label in zip(symptoms, labels):
        cluster_map[label].append(symptom)

    # ── 5. Pick canonical + compute centroid per cluster ─────────────────────
    clusters = []   # list of dicts, one per cluster

    for label, members in sorted(cluster_map.items()):
        indices  = [symptoms.index(s) for s in members]
        vecs     = embeddings[indices]

        # centroid = average embedding of cluster (L2-normalised)
        centroid = vecs.mean(axis=0)
        centroid = centroid / (np.linalg.norm(centroid) + 1e-9)

        # canonical = member closest to centroid
        sims      = vecs @ centroid # matrix multiplication (x,768)*(768,1) -> (x,1) also as the length is 1 (denominator magnitude 1) so product will give cosine similarity
        canonical = members[int(np.argmax(sims))] # out of (x,1) find the index where similarity is maximum
        synonyms  = [s for s in members if s != canonical]

        clusters.append({
            "label"    : label,            # cluster id (-1 = singleton)
            "canonical": canonical,        # best/main symptom name
            "synonyms" : synonyms,         # other names in cluster
            "centroid" : centroid,         # 768-dim average vector
            "members"  : members,          # all symptoms including canonical
            "size"     : len(members),
        })

    # ── 6. Save to pickle ─────────────────────────────────────────────────────
    #
    # We save everything needed to predict later:
    #   - clusters list
    #   - all symptoms + their embeddings (for reference)
    #
    payload = {
        "clusters"   : clusters,
        "symptoms"   : symptoms,
        "embeddings" : embeddings,
    }

    with open(PICKLE_FILE, "wb") as f:
        pickle.dump(payload, f)

    print(f"\n💾 Saved to {PICKLE_FILE}")
    print(f"   Clusters stored : {len(clusters)}")
    print(f"   Multi-member    : {sum(1 for c in clusters if c['size'] > 1)}")
    print(f"   Singletons      : {sum(1 for c in clusters if c['size'] == 1)}")

    # ── 7. Quick preview ──────────────────────────────────────────────────────
    print("\n── Sample clusters ──────────────────────────────────────────────")
    multi = [c for c in clusters if c["size"] >= 2][:10]
    for c in multi:
        print(f"  ✦ {c['canonical']}")
        for syn in c["synonyms"]:
            print(f"      └─ {syn}")

    print("\n✅ Build complete.")


# ─────────────────────────────────────────────────────────────────────────────
# PART 2 — PREDICT INPUT SYMPTOM → CLUSTER
# ─────────────────────────────────────────────────────────────────────────────

def predict(input_symptom: str):

    # ── 1. Load saved clusters ────────────────────────────────────────────────
    print(f"⏳ Loading clusters from {PICKLE_FILE} …")
    with open(PICKLE_FILE, "rb") as f:
        payload = pickle.load(f)

    clusters   = payload["clusters"]
    centroids  = np.array([c["centroid"] for c in clusters])  # (N_clusters, 768)

    # ── 2. Embed the input symptom ────────────────────────────────────────────
    tokenizer, model, device = load_model()
    input_clean = input_symptom.strip().lower()
    input_emb   = get_embeddings([input_clean], tokenizer, model, device)
    input_vec   = input_emb[0]   # shape (768,)

    # ── 3. Compare to every cluster centroid ──────────────────────────────────
    #
    # cosine similarity = dot product (vectors are L2-normalised)
    #
    similarities = centroids @ input_vec   # shape (N_clusters,)
    best_idx     = int(np.argmax(similarities))
    best_score   = float(similarities[best_idx])
    best_cluster = clusters[best_idx]

    # ── 4. Print result ───────────────────────────────────────────────────────
    print(f"\n{'─'*50}")
    print(f"  Input symptom  : {input_symptom}")
    print(f"{'─'*50}")

    if best_score < 0.60:
        # Very low similarity — doesn't belong to any existing cluster
        print(f"  ⚠️  No close match found (best score: {best_score:.3f})")
        print(f"     This symptom may be entirely new.")
    else:
        print(f"  ✅ Canonical symptom : {best_cluster['canonical']}")
        print(f"  📊 Similarity score  : {best_score:.3f}  ", end="")

        # human-readable confidence
        if   best_score > 0.90: print("(very high — almost certainly a synonym)")
        elif best_score > 0.80: print("(high — likely a synonym)")
        elif best_score > 0.70: print("(moderate — related symptom)")
        else:                   print("(low — loosely related)")

        print(f"\n  📋 All synonyms in this cluster:")
        if best_cluster["synonyms"]:
            for syn in best_cluster["synonyms"]:
                print(f"       └─ {syn}")
        else:
            print(f"       (no synonyms — this was a singleton cluster)")

    # ── 5. Also show top-3 closest clusters ───────────────────────────────────
    top3_idx   = np.argsort(similarities)[::-1][:3]
    print(f"\n  🔍 Top 3 closest clusters:")
    for rank, idx in enumerate(top3_idx, 1):
        c     = clusters[idx]
        score = float(similarities[idx])
        print(f"    {rank}. {c['canonical']:30s}  score: {score:.3f}  "
              f"(cluster size: {c['size']})")

    print(f"{'─'*50}\n")

    # ── 6. Return as dict (useful if calling from another script) ─────────────
    return {
        "input"           : input_symptom,
        "canonical"       : best_cluster["canonical"],
        "similarity_score": round(best_score, 4),
        "synonyms"        : best_cluster["synonyms"],
        "cluster_size"    : best_cluster["size"],
    }


# ─────────────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--build",   action="store_true",
                        help="Build clusters from features.csv and save to pickle")
    parser.add_argument("--predict", type=str, default=None,
                        help='Predict cluster for a symptom e.g. --predict "stomach ache"')
    args = parser.parse_args()

    if args.build:
        build_and_save()

    elif args.predict:
        predict(args.predict)

    else:
        print("Usage:")
        print("  python sapbert_pipeline.py --build")
        print('  python sapbert_pipeline.py --predict "stomach ache"')