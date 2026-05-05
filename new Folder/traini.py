import pandas as pd
import numpy as np
from xgboost import XGBClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, top_k_accuracy_score
import joblib

# ── STEP 1: Load ───────────────────────────────────────────────
df = pd.read_csv("newSample1.csv")
symptom_cols = [c for c in df.columns if c != "Disease"]

print(f"Original: {len(df)} rows, {df['Disease'].nunique()} diseases")

# ── STEP 2: Expand (fix the warning) ──────────────────────────
np.random.seed(42)
expanded_rows = []

for _, row in df.iterrows():
    disease  = row["Disease"]
    symptoms = row[symptom_cols].values

    expanded_rows.append(row.to_dict())       # keep original

    for _ in range(20):                       # 20 synthetic patients
        new_syms = symptoms.copy()
        for i, val in enumerate(new_syms):
            if val == 1 and np.random.random() < 0.3:
                new_syms[i] = 0              # randomly drop a symptom
        new_row = dict(zip(symptom_cols, new_syms))
        new_row["Disease"] = disease
        expanded_rows.append(new_row)

expanded = pd.DataFrame(expanded_rows)
print(f"Expanded: {len(expanded)} rows")     # should be ~14,000+

# ── STEP 3: Train ─────────────────────────────────────────────
X = expanded[symptom_cols]
y = expanded["Disease"]

le      = LabelEncoder()
y_enc   = le.fit_transform(y)

X_train, X_test, y_train, y_test = train_test_split(
    X, y_enc, test_size=0.2, stratify=y_enc, random_state=42
)

# model = XGBClassifier(
#     n_estimators=300,
#     max_depth=6,
#     learning_rate=0.05,
#     use_label_encoder=False,
#     eval_metric="mlogloss",
#     random_state=42,
#     verbosity=0,
#     n_jobs=-1,
# )
model = XGBClassifier(
    n_estimators=500,
    max_depth=7,
    learning_rate=0.03,
    
    
    use_label_encoder=False, 
    eval_metric="mlogloss",
    random_state=42,
    verbosity=0,
    n_jobs=-1,
)
model.fit(X_train, y_train)
# save
# Save models
joblib.dump(model, "model1.pkl")
joblib.dump(le, "le1.pkl")
print("💾 Models saved!")



# ── RESULTS ───────────────────────────────────────────────────
y_pred       = model.predict(X_test)
y_proba      = model.predict_proba(X_test)

acc  = accuracy_score(y_test, y_pred)
top3 = top_k_accuracy_score(y_test, y_proba, k=3)

print(f"\nTop-1 Accuracy : {acc*100:.1f}%")
print(f"Top-3 Accuracy : {top3*100:.1f}%")
# ```

# ---

# ## What To Expect After The Fix
# ```
# BEFORE (687 rows, no expansion):
#   Warning fires ✗
#   Accuracy: probably 20-40%  ← model barely learned anything

# AFTER (14,000+ rows, expanded):
#   Warning gone ✓
#   Accuracy: probably 65-80%  ← now it can actually learn patterns
# ```

# ---

# ## Why The Warning Goes Away
# ```
# After expansion:
#   Rows     = 14,427
#   Diseases = 687

# 687 / 14,427 = 4.7%   ← well under 50%

# sklearn is now happy. Each disease has ~21 examples
# to learn from instead of just 1.