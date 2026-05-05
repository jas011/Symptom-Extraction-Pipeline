"""
FIXED SapBERT Pipeline — Better Clustering
============================================
Fixes:
  1. PCA reduces 768 dims → 50 dims before clustering
  2. Tighter HDBSCAN epsilon so only truly similar symptoms cluster
  3. Cluster validation — breaks up bad clusters automatically
  4. Saves fixed pickle for predict_symptom.py to use

Usage:
    python build_clusters.py
"""

import pickle
import warnings
warnings.filterwarnings("ignore")
import json

import numpy as np
import pandas as pd
from tqdm import tqdm
from collections import defaultdict

INPUT_CSV   = "./data/dataset/new.csv"          # ← change path if needed
PICKLE_FILE = "symptom_clusters1.pkl"
MODEL_NAME  = "cambridgeltl/SapBERT-from-PubMedBERT-fulltext"

# ── Clustering config ─────────────────────────────────────────────────────────
PCA_DIMS        = 75     # reduce from 768 → 50 before clustering
EPSILON         = 0.12   # tighter than before (was 0.15)
                         # cosine distance < 0.10 → similarity > 0.90
MIN_CLUSTER     = 2      # minimum symptoms per cluster
MAX_CLUSTER     = 8      # clusters larger than this get re-examined
COHERENCE_MIN   = 0.63   # minimum avg pairwise similarity inside a cluster
                         # below this → cluster is bad → split into singletons


# ─────────────────────────────────────────────────────────────────────────────
# Load model + embed
# ─────────────────────────────────────────────────────────────────────────────

def load_model():
    from transformers import AutoTokenizer, AutoModel
    import torch
    print("⏳ Loading SapBERT …")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model     = AutoModel.from_pretrained(MODEL_NAME)
    model.eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model  = model.to(device)
    print(f"   Running on: {device}")
    return tokenizer, model, device


def get_embeddings(texts, tokenizer, model, device, batch_size=64):
    import torch
    all_embs = []
    for i in tqdm(range(0, len(texts), batch_size), desc="Embedding"):
        batch   = texts[i : i + batch_size]
        encoded = tokenizer(
            batch, padding=True, truncation=True,
            max_length=64, return_tensors="pt"
        ).to(device)
        with torch.no_grad():
            out = model(**encoded)
        emb   = out.last_hidden_state[:, 0, :].cpu().numpy()
        norms = np.linalg.norm(emb, axis=1, keepdims=True)
        emb   = emb / np.maximum(norms, 1e-9)
        all_embs.append(emb)
    return np.vstack(all_embs)


# ─────────────────────────────────────────────────────────────────────────────
# Cluster validation
# ─────────────────────────────────────────────────────────────────────────────

def cluster_is_coherent(member_vecs: np.ndarray) -> tuple[bool, float]:
    """
    Check if all symptoms in a cluster are genuinely similar to each other.

    Returns (is_coherent, avg_pairwise_similarity)

    A cluster is BAD if its average internal similarity is below COHERENCE_MIN.
    Example of BAD cluster:
        feeling hopeless    ← unrelated
        pain in lower limb  ← unrelated
        hallucinations      ← unrelated
    Their pairwise similarity would be very low → caught here.
    """
    if len(member_vecs) < 2:
        return True, 1.0

    # pairwise cosine similarity (vectors are L2-normalised → dot product)
    sim_matrix = member_vecs @ member_vecs.T   # (n, n)

    # take upper triangle only (avoid counting diagonal / duplicates)
    n = len(member_vecs)
    upper_idx = np.triu_indices(n, k=1)
    pairwise_sims = sim_matrix[upper_idx]

    avg_sim = float(pairwise_sims.mean())
    return avg_sim >= COHERENCE_MIN, avg_sim


# ─────────────────────────────────────────────────────────────────────────────
# Build
# ─────────────────────────────────────────────────────────────────────────────

def build():

    # ── 1. Load symptoms ──────────────────────────────────────────────────────
    df       = pd.read_csv(INPUT_CSV)
    symptoms = df["features"].dropna().tolist()
    symptoms = [s.strip().lower() for s in symptoms]
    symptoms = [s for s in symptoms if s]
    symptoms = list(dict.fromkeys(symptoms))
    print(f"✅ Loaded {len(symptoms)} symptoms")

    # ── 2. Embed ──────────────────────────────────────────────────────────────
    tokenizer, model, device = load_model()
    embeddings = get_embeddings(symptoms, tokenizer, model, device)
    print(f"✅ Embeddings: {embeddings.shape}")

    # ── 3. PCA — reduce 768 → 50 dims ────────────────────────────────────────
    #
    # Why PCA?
    # Clustering in 768 dimensions is unreliable — all points seem far apart.
    # PCA keeps the most important structure and discards noise.
    # 50 dims preserves ~90% of variance for medical text embeddings.
    #
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import normalize

    print(f"⏳ PCA: 768 → {PCA_DIMS} dims …")
    pca          = PCA(n_components=PCA_DIMS, random_state=42)
    emb_reduced  = pca.fit_transform(embeddings)       # (N, 50)
    emb_reduced  = normalize(emb_reduced, norm="l2")   # re-normalise after PCA
    print(f"   Explained variance: {pca.explained_variance_ratio_.sum()*100:.1f}%")

    # ── 4. Cluster on reduced embeddings ─────────────────────────────────────
    from sklearn.metrics.pairwise import cosine_similarity as cos_sim

    print("⏳ Building distance matrix …")
    sim_matrix  = cos_sim(emb_reduced)
    dist_matrix = (1.0 - sim_matrix).clip(0, 2).astype(np.float64)  # ← add this

    try:
        import hdbscan
        print(f"⏳ HDBSCAN (epsilon={EPSILON}) …")
        clusterer = hdbscan.HDBSCAN(
            min_cluster_size          = MIN_CLUSTER,
            min_samples               = 1,
            metric                    = "precomputed",
            cluster_selection_epsilon = EPSILON,
        )
        labels = clusterer.fit_predict(dist_matrix)
    except ImportError:
        from sklearn.cluster import DBSCAN
        print(f"⏳ DBSCAN (epsilon={EPSILON}) …")
        labels = DBSCAN(
            eps=EPSILON, min_samples=MIN_CLUSTER, metric="precomputed"
        ).fit_predict(dist_matrix)

    raw_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    print(f"✅ Raw clusters before validation: {raw_clusters}")

    # ── 5. Validate every cluster — break up bad ones ─────────────────────────
    cluster_map = defaultdict(list)
    for symptom, label in zip(symptoms, labels):
        cluster_map[label].append(symptom)

    validated_clusters = []
    broken_count       = 0

    for label, members in sorted(cluster_map.items()):

        if label == -1:
            # Singletons — add each as its own entry
            for s in members:
                validated_clusters.append([s])
            continue

        indices      = [symptoms.index(s) for s in members]
        member_vecs  = emb_reduced[indices]

        coherent, avg_sim = cluster_is_coherent(member_vecs)

        if coherent:
            validated_clusters.append(members)
        else:
            # Bad cluster — split every member into its own singleton
            broken_count += len(members)
            for s in members:
                validated_clusters.append([s])
            print(f"   ⚠️  Broke bad cluster (avg sim={avg_sim:.3f}): {members}")

    print(f"✅ Clusters after validation: {len(validated_clusters)}")
    print(f"   Symptoms moved to singletons due to bad clusters: {broken_count}")

    # ── 6. Build final cluster dicts ──────────────────────────────────────────
    clusters = []

    for members in validated_clusters:
        indices     = [symptoms.index(s) for s in members]
        vecs_orig   = embeddings[indices]     # original 768-dim for centroid
        vecs_pca    = emb_reduced[indices]    # PCA 50-dim

        # centroid in original 768-dim space (for predict_symptom.py)
        centroid    = vecs_orig.mean(axis=0)
        centroid    = centroid / (np.linalg.norm(centroid) + 1e-9)

        # canonical = member closest to centroid
        sims        = vecs_orig @ centroid
        canonical   = members[int(np.argmax(sims))]
        synonyms    = [s for s in members if s != canonical]

        clusters.append({
            "canonical": canonical,
            "synonyms" : synonyms,
            "centroid" : centroid,
            "members"  : members,
            "size"     : len(members),
        })

    # ── 7. Save ───────────────────────────────────────────────────────────────
    payload = {
        "clusters"  : clusters,
        "symptoms"  : symptoms,
        "embeddings": embeddings,    # original 768-dim (used by predictor)
    }
    with open(PICKLE_FILE, "wb") as f:
        pickle.dump(payload, f)

    print(f"\n💾 Saved → {PICKLE_FILE}")
    multi = [c for c in clusters if c["size"] > 1]
    print(f"   Multi-member clusters : {len(multi)}")
    print(f"   Singletons            : {len(clusters) - len(multi)}")


    # JSON: { canonical: [synonym, ...] }

   
    json_dict = {
    row["canonical"]: row["synonyms"] if row["synonyms"] else []
    for row in clusters
    }
    
    with open("OUTPUT_JSON.json", "w") as f:
       json.dump(json_dict, f, indent=2)
    
    # ── 8. Preview good clusters ──────────────────────────────────────────────
    print("\n── Sample clusters ──────────────────────────────────────────────")
    for c in sorted(multi, key=lambda x: -x["size"])[:15]:
        print(f"  ✦ {c['canonical']}  (size {c['size']})")
        for syn in c["synonyms"]:
            print(f"      └─ {syn}")

    print("\n✅ Build complete.")


if __name__ == "__main__":
    build()