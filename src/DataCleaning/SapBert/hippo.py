"""
HPO Auto-Expansion Pipeline
=============================
What this does:
  1. Downloads the HPO ontology file (hp.obo) — free, no account needed
  2. For each symptom in your features.csv, searches HPO for matching concepts
  3. Pulls all official synonyms from HPO for that concept
  4. Adds them to your dataset → expanded_features.csv

Then you re-run build_clusters.py on expanded_features.csv for much better clustering.

Install:
    pip install pronto requests pandas tqdm

Usage:
    python expand_with_hpo.py
"""

import re
import requests
import pandas as pd
from tqdm import tqdm

try:
    import pronto
except ImportError:
    raise ImportError("Run:  pip install pronto")

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────

INPUT_CSV   = "./src/data/features.csv"    
OUTPUT_CSV   = "expanded_features.csv"
HPO_URL      = "https://raw.githubusercontent.com/obophenotype/human-phenotype-ontology/master/hp.obo"
HPO_FILE     = "hp.obo"          # cached locally after first download

# How similar a symptom name must be to match an HPO term (0–1)
# Lower = more matches but more false positives
MATCH_THRESHOLD = 0.60


# ─────────────────────────────────────────────────────────────────────────────
# STEP 1 — Download HPO
# ─────────────────────────────────────────────────────────────────────────────

def download_hpo():
    import os
    if os.path.exists(HPO_FILE):
        print(f"✅ HPO file already exists: {HPO_FILE}  (skipping download)")
        return

    print(f"⏳ Downloading HPO ontology from GitHub …")
    print(f"   URL: {HPO_URL}")
    print(f"   This is ~50MB and may take a minute …")

    response = requests.get(HPO_URL, stream=True)
    response.raise_for_status()

    total = int(response.headers.get("content-length", 0))
    with open(HPO_FILE, "wb") as f, tqdm(
        total=total, unit="B", unit_scale=True, desc="Downloading"
    ) as bar:
        for chunk in response.iter_content(chunk_size=8192):
            f.write(chunk)
            bar.update(len(chunk))

    print(f"✅ Downloaded → {HPO_FILE}")


# ─────────────────────────────────────────────────────────────────────────────
# STEP 2 — Load HPO + build lookup
# ─────────────────────────────────────────────────────────────────────────────

def load_hpo(hpo_file: str) -> dict:
    """
    Load HPO ontology and build a lookup dictionary.

    Returns a dict where:
        key   = any term name or synonym (lowercase)
        value = {
            "id":         HPO concept ID  e.g. "HP:0002014"
            "name":       official name   e.g. "Diarrhea"
            "synonyms":   list of all synonyms
            "definition": definition text
        }

    Example:
        lookup["loose stool"]    → { id: HP:0002014, name: Diarrhea, ... }
        lookup["watery stool"]   → { id: HP:0002014, name: Diarrhea, ... }
        lookup["diarrhea"]       → { id: HP:0002014, name: Diarrhea, ... }
    """
    print(f"⏳ Loading HPO ontology …")
    ont = pronto.Ontology(hpo_file)

    lookup = {}   # term_string (lowercase) → concept info

    for term in tqdm(ont.terms(), desc="Building HPO lookup"):

        # Collect all names for this concept
        all_names = [term.name]
        synonyms  = [syn.description for syn in term.synonyms]
        all_names += synonyms

        # Clean names
        all_names = [n.strip().lower() for n in all_names if n]

        concept_info = {
            "id"        : term.id,
            "name"      : term.name,
            "synonyms"  : synonyms,
            "definition": str(term.definition) if term.definition else "",
        }

        for name in all_names:
            lookup[name] = concept_info

    print(f"✅ HPO loaded: {len(lookup):,} term entries across {len(list(ont.terms())):,} concepts")
    return lookup


# ─────────────────────────────────────────────────────────────────────────────
# STEP 3 — Match each symptom to HPO
# ─────────────────────────────────────────────────────────────────────────────

def clean(text: str) -> str:
    """Lowercase, strip punctuation for matching."""
    return re.sub(r"[^a-z0-9 ]", "", text.strip().lower())


def find_hpo_match(symptom: str, lookup: dict) -> dict | None:
    """
    Try to find an HPO concept for a given symptom string.

    Strategy (in order):
      1. Exact match             "diarrhea" → HP:0002014  ✅
      2. Exact match after clean "diarrhea." → HP:0002014 ✅
      3. Substring match         "chronic diarrhea" contains "diarrhea" → HP:0002014
      4. No match                return None
    """
    s = symptom.strip().lower()
    s_clean = clean(s)

    # 1. Exact match
    if s in lookup:
        return lookup[s]

    # 2. Exact match after cleaning
    if s_clean in lookup:
        return lookup[s_clean]

    # 3. Substring match — check if any HPO key is contained in the symptom
    #    or the symptom is contained in any HPO key
    #    (catches "abdominal pain" matching "pain abdomen" etc.)
    best_match = None
    best_len   = 0
    for key in lookup:
        if key in s_clean or s_clean in key:
            # prefer longer matches (more specific)
            if len(key) > best_len:
                best_match = lookup[key]
                best_len   = len(key)

    return best_match


# ─────────────────────────────────────────────────────────────────────────────
# STEP 4 — Expand dataset
# ─────────────────────────────────────────────────────────────────────────────

def expand(symptoms: list[str], lookup: dict) -> tuple[list[str], dict]:
    """
    For each symptom, find its HPO synonyms and add them to the dataset.

    Returns:
        expanded_symptoms  — original + all new synonyms (deduplicated)
        expansion_map      — { original_symptom: [new synonyms added] }
    """
    expanded  = list(symptoms)               # start with original 533
    seen      = set(s.lower() for s in symptoms)
    expansion_map = {}
    matched   = 0
    not_found = []

    for symptom in tqdm(symptoms, desc="Matching to HPO"):
        match = find_hpo_match(symptom, lookup)

        if match is None:
            not_found.append(symptom)
            continue

        matched += 1
        new_syns = []

        # Add official HPO name if not already in dataset
        official = match["name"].strip().lower()
        if official and official not in seen:
            expanded.append(official)
            seen.add(official)
            new_syns.append(official)

        # Add all HPO synonyms if not already in dataset
        for syn in match["synonyms"]:
            syn_clean = syn.strip().lower()
            # Remove parenthetical qualifiers e.g. "Diarrhea (finding)"
            syn_clean = re.sub(r"\(.*?\)", "", syn_clean).strip()
            if syn_clean and syn_clean not in seen:
                expanded.append(syn_clean)
                seen.add(syn_clean)
                new_syns.append(syn_clean)

        if new_syns:
            expansion_map[symptom] = new_syns

    print(f"\n✅ Matched {matched}/{len(symptoms)} symptoms to HPO")
    print(f"   Could not match: {len(not_found)} symptoms")
    if not_found:
        print(f"   Unmatched: {not_found[:10]} {'...' if len(not_found) > 10 else ''}")

    return expanded, expansion_map


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():

    # ── Load original symptoms ────────────────────────────────────────────────
    df       = pd.read_csv(INPUT_CSV)
    symptoms = df["features"].dropna().tolist()
    symptoms = [s.strip().lower() for s in symptoms if s.strip()]
    symptoms = list(dict.fromkeys(symptoms))
    print(f"✅ Loaded {len(symptoms)} original symptoms")

    # ── Download + load HPO ───────────────────────────────────────────────────
    download_hpo()
    lookup = load_hpo(HPO_FILE)

    # ── Expand ────────────────────────────────────────────────────────────────
    expanded, expansion_map = expand(symptoms, lookup)

    print(f"\n📊 Dataset size:")
    print(f"   Before expansion : {len(symptoms):>5} symptoms")
    print(f"   After expansion  : {len(expanded):>5} symptoms")
    print(f"   New terms added  : {len(expanded) - len(symptoms):>5}")

    # ── Save expanded dataset ─────────────────────────────────────────────────
    pd.DataFrame({"features": expanded}).to_csv(OUTPUT_CSV, index=False)
    print(f"\n💾 Saved → {OUTPUT_CSV}")

    # ── Preview some expansions ───────────────────────────────────────────────
    print("\n── Sample expansions ────────────────────────────────────────────")
    count = 0
    for original, new_syns in expansion_map.items():
        if count >= 10:
            break
        print(f"  ✦ {original}")
        for s in new_syns[:4]:
            print(f"      └─ {s}  (added from HPO)")
        count += 1

    print(f"\n✅ Done. Now re-run build_clusters.py using {OUTPUT_CSV}")
    print(f"   Change INPUT_CSV = '{OUTPUT_CSV}' in build_clusters.py")


if __name__ == "__main__":
    main()