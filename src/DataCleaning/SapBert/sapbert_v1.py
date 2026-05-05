"""
SapBERT Symptom Clustering Pipeline
=====================================
Input:  features.csv  (one symptom per row, header = 'features')
Output: symptom_clusters.csv  — canonical symptom + synonyms
        symptom_clusters.json — same data as JSON dict

Usage:
    pip install transformers torch scikit-learn hdbscan pandas numpy tqdm
    python sapbert_symptom_clustering.py

Tested with Python 3.9+
"""

import json
import re
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from tqdm import tqdm

# ── 1. Load symptoms ──────────────────────────────────────────────────────────

INPUT_CSV   = "./src/data/features.csv"          # ← change path if needed
OUTPUT_CSV  = "symptom_clusters.csv"
OUTPUT_JSON = "symptom_clusters.json"

df = pd.read_csv(INPUT_CSV)
symptoms_raw = df["features"].dropna().tolist()

# Basic cleaning: strip whitespace, lowercase
symptoms = [s.strip().lower() for s in symptoms_raw]
symptoms = [s for s in symptoms if s]          # remove empty strings
symptoms = list(dict.fromkeys(symptoms))        # deduplicate, preserve order

print(f"✅ Loaded {len(symptoms)} unique symptoms")


# ── 2. SapBERT embeddings ─────────────────────────────────────────────────────

from transformers import AutoTokenizer, AutoModel
import torch

MODEL_NAME = "cambridgeltl/SapBERT-from-PubMedBERT-fulltext"

print(f"\n⏳ Loading SapBERT model: {MODEL_NAME}")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model     = AutoModel.from_pretrained(MODEL_NAME)
model.eval()

device = "cuda" if torch.cuda.is_available() else "cpu"
model  = model.to(device)
print(f"   Running on: {device}")


def get_embeddings(texts: list[str], batch_size: int = 64) -> np.ndarray:
    """Return [CLS] token embeddings for a list of texts (L2-normalised)."""
    all_embeddings = []
    for i in tqdm(range(0, len(texts), batch_size), desc="Embedding"):
        batch = texts[i : i + batch_size]
        encoded = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=64,
            return_tensors="pt",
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


embeddings = get_embeddings(symptoms)
print(f"✅ Embeddings shape: {embeddings.shape}")   # (N, 768)


# ── 3. Clustering with HDBSCAN ────────────────────────────────────────────────

try:
    import hdbscan
    USE_HDBSCAN = True
except ImportError:
    print("⚠️  hdbscan not found — falling back to DBSCAN. "
          "Install with: pip install hdbscan")
    USE_HDBSCAN = False

from sklearn.metrics.pairwise import cosine_similarity

# Cosine distance matrix  (1 − similarity)
print("\n⏳ Computing cosine distance matrix …")
sim_matrix  = cosine_similarity(embeddings)
dist_matrix = (1.0 - sim_matrix).clip(0, 2).astype(np.float64)    # numerical safety

print(dist_matrix.shape)

if USE_HDBSCAN:
    print("⏳ Clustering with HDBSCAN …")
    clusterer = hdbscan.HDBSCAN(
        min_cluster_size  = 2,      # at least 2 symptoms per cluster
        min_samples       = 1,      # allow small clusters
        metric="precomputed",
        cluster_selection_epsilon = 0.15,   # ≈ cosine similarity > 0.85
    )
    labels = clusterer.fit_predict(dist_matrix)
else:
    from sklearn.cluster import DBSCAN
    print("⏳ Clustering with DBSCAN …")
    clusterer = DBSCAN(
        eps         = 0.15,   # cosine distance threshold
        min_samples = 2,
       metric="precomputed"
    )
    labels = clusterer.fit_predict(dist_matrix)

n_clusters  = len(set(labels)) - (1 if -1 in labels else 0)
n_noise     = list(labels).count(-1)
print(f"✅ Found {n_clusters} clusters, {n_noise} singletons (noise)")


# ── 4. Build cluster → symptom mapping ───────────────────────────────────────

from collections import defaultdict

cluster_map: dict[int, list[str]] = defaultdict(list)
for symptom, label in zip(symptoms, labels):
    cluster_map[label].append(symptom)


# ── 5. Choose canonical symptom per cluster ───────────────────────────────────
#
# Heuristic (no external ontology needed):
#   Pick the term whose embedding is **closest to the cluster centroid**.
#   Ties broken by shortest string (more likely to be the base medical term).

def pick_canonical(cluster_symptoms: list[str], all_symptoms: list[str],
                   all_embeddings: np.ndarray) -> str:
    if len(cluster_symptoms) == 1:
        return cluster_symptoms[0]

    indices  = [all_symptoms.index(s) for s in cluster_symptoms]
    vecs     = all_embeddings[indices]
    centroid = vecs.mean(axis=0)
    centroid /= np.linalg.norm(centroid) + 1e-9

    sims     = vecs @ centroid                      # dot product = cosine sim (normalised)
    best_idx = int(np.argmax(sims))
    return cluster_symptoms[best_idx]


# ── 6. Assemble results ───────────────────────────────────────────────────────

records = []

# Clustered symptoms
for label, cluster_symptoms in sorted(cluster_map.items()):
    if label == -1:
        continue  # handle singletons separately
    canonical = pick_canonical(cluster_symptoms, symptoms, embeddings)
    synonyms  = [s for s in cluster_symptoms if s != canonical]
    records.append({
        "symptom_id"       : f"S{len(records)+1:04d}",
        "canonical_symptom": canonical,
        "synonyms"         : ", ".join(synonyms),
        "cluster_size"     : len(cluster_symptoms),
    })

# Singleton symptoms (noise label = -1)  → each becomes its own entry
for symptom in cluster_map.get(-1, []):
    records.append({
        "symptom_id"       : f"S{len(records)+1:04d}",
        "canonical_symptom": symptom,
        "synonyms"         : "",
        "cluster_size"     : 1,
    })

# Sort: multi-member clusters first, then singletons, both alphabetically
records.sort(key=lambda r: (-r["cluster_size"], r["canonical_symptom"]))

result_df = pd.DataFrame(records)
print(f"\n✅ Final canonical symptoms: {len(result_df)}")
print(f"   Multi-symptom clusters  : {(result_df['cluster_size'] > 1).sum()}")
print(f"   Singletons              : {(result_df['cluster_size'] == 1).sum()}")


# ── 7. Save outputs ───────────────────────────────────────────────────────────

result_df.to_csv(OUTPUT_CSV, index=False)
print(f"\n💾 Saved CSV  → {OUTPUT_CSV}")

# JSON: { canonical: [synonym, ...] }
json_dict = {
    row["canonical_symptom"]: row["synonyms"].split(", ") if row["synonyms"] else []
    for _, row in result_df.iterrows()
}
with open(OUTPUT_JSON, "w") as f:
    json.dump(json_dict, f, indent=2)
print(f"💾 Saved JSON → {OUTPUT_JSON}")


# ── 8. Preview ────────────────────────────────────────────────────────────────

print("\n── Sample clusters (size ≥ 2) ──")
preview = result_df[result_df["cluster_size"] >= 2].head(15)
for _, row in preview.iterrows():
    print(f"  [{row['symptom_id']}] {row['canonical_symptom']}")
    if row["synonyms"]:
        for syn in row["synonyms"].split(", "):
            print(f"          └─ {syn}")

print("\n✅ Pipeline complete.")