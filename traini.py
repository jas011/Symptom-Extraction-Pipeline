import pandas as pd
import numpy as np
from xgboost import XGBClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, top_k_accuracy_score, classification_report
import joblib

print("=" * 70)
print("IMPROVED DISEASE PREDICTION MODEL")
print("=" * 70)

# ── STEP 1: Load & Clean ───────────────────────────────────────
df = pd.read_csv("newSample1.csv")
symptom_cols = [c for c in df.columns if c != "Disease"]

print(f"\n📊 Original: {len(df)} rows, {df['Disease'].nunique()} unique diseases")

# CRITICAL: Remove diseases with 0 symptoms (can't be predicted!)
symptom_counts = df[symptom_cols].sum(axis=1)
df_clean = df[symptom_counts > 0].copy()

removed = len(df) - len(df_clean)
print(f"🧹 Removed {removed} diseases with 0 symptoms")

# Remove duplicate diseases (keep first occurrence)
df_clean = df_clean.drop_duplicates(subset=['Disease'], keep='first')
print(f"🧹 After removing duplicates: {len(df_clean)} diseases")

# Optional: Remove diseases with only 1 symptom (too ambiguous)
symptom_counts_clean = df_clean[symptom_cols].sum(axis=1)
df_clean = df_clean[symptom_counts_clean >= 2].copy()
print(f"🧹 After removing 1-symptom diseases: {len(df_clean)} diseases")

print(f"\n✓ Clean dataset: {len(df_clean)} diseases, avg {symptom_counts_clean.mean():.1f} symptoms/disease")

# ── STEP 2: Enhanced Expansion ─────────────────────────────────
np.random.seed(42)
expanded_rows = []

for _, row in df_clean.iterrows():
    disease = row["Disease"]
    symptoms = row[symptom_cols].values
    
    # Keep original
    expanded_rows.append(row.to_dict())
    
    # Generate 30 synthetic patients per disease (more variety)
    for _ in range(30):
        new_syms = symptoms.copy()
        
        # Strategy 1: Random dropout (30% chance to drop each symptom)
        for i, val in enumerate(new_syms):
            if val == 1 and np.random.random() < 0.30:
                new_syms[i] = 0
        
        # Strategy 2: Ensure at least 1 symptom remains
        if new_syms.sum() == 0:
            # If all dropped, keep at least one random original symptom
            original_symptom_indices = np.where(symptoms == 1)[0]
            if len(original_symptom_indices) > 0:
                keep_idx = np.random.choice(original_symptom_indices)
                new_syms[keep_idx] = 1
        
        new_row = dict(zip(symptom_cols, new_syms))
        new_row["Disease"] = disease
        expanded_rows.append(new_row)

expanded = pd.DataFrame(expanded_rows)
print(f"\n📈 Expanded: {len(expanded)} rows ({len(expanded)/len(df_clean):.1f}x expansion)")

# ── STEP 3: Train with Better Parameters ───────────────────────
X = expanded[symptom_cols]
y = expanded["Disease"]

le = LabelEncoder()
y_enc = le.fit_transform(y)

X_train, X_test, y_train, y_test = train_test_split(
    X, y_enc, test_size=0.2, stratify=y_enc, random_state=42
)

print(f"\n🔧 Training set: {len(X_train)} samples")
print(f"🔧 Test set: {len(X_test)} samples")
print(f"🔧 Number of classes: {len(le.classes_)}")

# Better hyperparameters
model = XGBClassifier(
    n_estimators=500,           # More trees
    max_depth=8,                # Deeper trees
    learning_rate=0.03,         # Lower learning rate
    subsample=0.8,              # Row sampling
    colsample_bytree=0.8,       # Column sampling
    min_child_weight=3,         # Prevent overfitting
    gamma=0.1,                  # Regularization
    use_label_encoder=False,
    eval_metric="mlogloss",
    random_state=42,
    verbosity=0,
    n_jobs=-1,
)

print("\n🚀 Training model...")
model.fit(X_train, y_train)

# Save models
joblib.dump(model, "model.pkl")
joblib.dump(le, "le.pkl")
print("💾 Models saved!")

# ── STEP 4: Comprehensive Evaluation ───────────────────────────
print("\n" + "=" * 70)
print("RESULTS")
print("=" * 70)

y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)

# Calculate accuracies
acc_top1 = accuracy_score(y_test, y_pred)
acc_top3 = top_k_accuracy_score(y_test, y_proba, k=3)
acc_top5 = top_k_accuracy_score(y_test, y_proba, k=5)

print(f"\n🎯 Top-1 Accuracy: {acc_top1*100:.1f}%")
print(f"🎯 Top-3 Accuracy: {acc_top3*100:.1f}%")
print(f"🎯 Top-5 Accuracy: {acc_top5*100:.1f}%")

# Sample predictions
print("\n" + "=" * 70)
print("SAMPLE PREDICTIONS")
print("=" * 70)

num_samples = 5
sample_indices = np.random.choice(len(X_test), num_samples, replace=False)

for idx in sample_indices:
    true_label = le.inverse_transform([y_test.iloc[idx]])[0]
    
    # Get top 3 predictions
    probs = y_proba[idx]
    top3_indices = np.argsort(probs)[-3:][::-1]
    top3_diseases = le.inverse_transform(top3_indices)
    top3_probs = probs[top3_indices]
    
    # Get input symptoms
    input_symptoms = X_test.iloc[idx]
    active_symptoms = [symptom_cols[i] for i in range(len(symptom_cols)) if input_symptoms.iloc[i] == 1]
    
    print(f"\n📋 True Disease: {true_label}")
    print(f"   Symptoms: {', '.join(active_symptoms[:5])}{'...' if len(active_symptoms) > 5 else ''}")
    print(f"   Top 3 Predictions:")
    for i, (disease, prob) in enumerate(zip(top3_diseases, top3_probs), 1):
        marker = "✓" if disease == true_label else " "
        print(f"     {marker} {i}. {disease}: {prob*100:.1f}%")

print("\n" + "=" * 70)
print("✅ Training Complete!")
print("=" * 70)