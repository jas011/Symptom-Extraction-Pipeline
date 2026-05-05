#!/usr/bin/env python3
"""
Smart Symptom Generator with Filtering & Cleaning
- Removes lab findings and disease names from symptoms
- Generates symptoms for diseases with few/no symptoms
- Validates and cleans all data
"""

import csv
import os
import re
from pathlib import Path
import time
from typing import Optional, List, Set
from openai import OpenAI, APIError, RateLimitError
import json

# ============================================================================
# CONFIGURATION
# ============================================================================

API_KEY = ""
MODEL = "gpt-4o-mini"
MIN_SYMPTOM_COUNT = 5  # Generate if disease has fewer than this many symptoms
API_DELAY = 0.5
MAX_RETRIES = 3

INPUT_FILE = './data/dataset/new_df1.csv'
OUTPUT_FILE = './data/dataset/new.csv'
LOG_FILE = './data/outputs/generation_log.txt'

# ============================================================================
# NOISE FILTERS - Things to Remove from Symptoms
# ============================================================================

# Lab findings and medical test results (NOT symptoms)
LAB_FINDINGS = {
    # Blood tests
    'elevated alt', 'elevated ast', 'elevated alkaline phosphatase',
    'low hemoglobin', 'high hemoglobin', 'elevated white blood cell',
    'low platelet', 'high platelet', 'abnormal liver enzymes',
    'elevated bilirubin', 'low bilirubin', 'elevated creatinine',
    'high glucose', 'low glucose', 'elevated lipase', 'elevated amylase',
    'positive blood culture', 'abnormal ekg', 'abnormal ecg',
    
    # Imaging findings
    'enlarged liver', 'enlarged spleen', 'fluid in abdomen',
    'gallstones', 'kidney stones', 'porcelain gallbladder',
    'dilated bile duct', 'thickened gallbladder wall',
    
    # Diagnostic procedures
    'positive hida scan', 'abnormal ultrasound', 'abnormal ct scan',
    'abnormal mri', 'abnormal x-ray',
    
    # Medical history (not current symptoms)
    'history of', 'previous', 'past medical history',
    'family history', 'receiving blood transfusion',
    'receiving unsterile injections', 'extra marital contacts',
    
    # Anatomical descriptions (findings, not symptoms)
    'nodular', 'multinodular', 'thyroid nodule', 'breast mass',
}

# Disease names that sometimes appear in symptoms
DISEASE_TERMS = {
    'diabetes', 'hypertension', 'cancer', 'tuberculosis',
    'hepatitis', 'aids', 'hiv', 'cholestasis', 'cirrhosis',
    'appendicitis', 'cholecystitis', 'gastroenteritis',
    'pneumonia', 'bronchitis', 'asthma', 'copd',
    'arthritis', 'osteoporosis', 'anemia', 'leukemia',
}

# Vague or non-specific terms
VAGUE_TERMS = {
    'discomfort', 'general discomfort', 'general unsteadiness',
    'unwell feeling', 'not feeling well', 'feeling sick',
}

# ============================================================================
# SYMPTOM VALIDATION
# ============================================================================

VALID_SYMPTOM_CATEGORIES = {
    # Pain symptoms
    'pain', 'ache', 'aching', 'cramping', 'tender', 'sore',
    
    # Digestive symptoms
    'nausea', 'vomiting', 'diarrhea', 'constipation', 'bloating',
    'indigestion', 'heartburn', 'reflux',
    
    # Respiratory symptoms
    'cough', 'breathlessness', 'wheezing', 'congestion', 'sneezing',
    
    # Skin symptoms
    'rash', 'itching', 'redness', 'swelling', 'bruising',
    
    # Neurological symptoms
    'headache', 'dizziness', 'confusion', 'weakness', 'numbness',
    
    # Constitutional symptoms
    'fever', 'fatigue', 'chills', 'sweating', 'weight loss',
}

# ============================================================================
# OPENAI CLIENT INITIALIZATION
# ============================================================================

def load_openai():
    """Initialize and test OpenAI client."""
    print("Initializing OpenAI client...")
    client = OpenAI(api_key=API_KEY)
    
    try:
        test = client.chat.completions.create(
            model=MODEL,
            max_tokens=10,
            messages=[{"role": "user", "content": "test"}]
        )
        print(f"✓ Connection test passed")
        print(f"  Model: {MODEL}\n")
        return client
    except Exception as e:
        print(f"✗ Connection test FAILED: {e}")
        exit(1)

client = load_openai()

# ============================================================================
# DATA CLEANING FUNCTIONS
# ============================================================================

def is_lab_finding(symptom: str) -> bool:
    """Check if a symptom is actually a lab finding."""
    symptom_lower = symptom.lower().strip()
    
    # Check against known lab findings
    for lab in LAB_FINDINGS:
        if lab in symptom_lower:
            return True
    
    # Pattern matching for lab-like terms
    lab_patterns = [
        r'\belevated\b.*\b(level|count|value)\b',
        r'\blow\b.*\b(level|count|value)\b',
        r'\babnormal\b.*\b(test|result|finding)\b',
        r'\bpositive\b.*\b(test|culture|scan)\b',
        r'\b(increased|decreased)\b.*\b(level|concentration)\b',
    ]
    
    for pattern in lab_patterns:
        if re.search(pattern, symptom_lower):
            return True
    
    return False


def is_disease_name(symptom: str) -> bool:
    """Check if symptom is actually a disease name."""
    symptom_lower = symptom.lower().strip()
    
    # Check against known disease terms
    for disease in DISEASE_TERMS:
        if symptom_lower == disease or symptom_lower.startswith(disease + ' '):
            return True
    
    return False


def is_vague_symptom(symptom: str) -> bool:
    """Check if symptom is too vague to be useful."""
    symptom_lower = symptom.lower().strip()
    return symptom_lower in VAGUE_TERMS


def is_valid_symptom(symptom: str) -> bool:
    """
    Comprehensive check if a symptom is valid.
    Returns False if it's a lab finding, disease name, or too vague.
    """
    if not symptom or len(symptom.strip()) < 3:
        return False
    
    if is_lab_finding(symptom):
        return False
    
    if is_disease_name(symptom):
        return False
    
    if is_vague_symptom(symptom):
        return False
    
    return True


def clean_symptom(symptom: str) -> str:
    """Clean and normalize a single symptom."""
    # Remove extra whitespace
    symptom = ' '.join(symptom.split())
    
    # Remove trailing/leading punctuation
    symptom = symptom.strip('.,;:-')
    
    # Lowercase
    symptom = symptom.lower()
    
    # Remove parenthetical notes
    symptom = re.sub(r'\([^)]*\)', '', symptom).strip()
    
    return symptom


def clean_symptom_list(symptom_string: str) -> List[str]:
    """
    Parse, clean, and filter a comma-separated symptom list.
    Returns only valid symptoms.
    """
    if not symptom_string:
        return []
    
    # Split by comma
    symptoms = [s.strip() for s in symptom_string.split(',')]
    
    # Clean each symptom
    cleaned = []
    for symptom in symptoms:
        symptom = clean_symptom(symptom)
        
        # Only keep if valid
        if is_valid_symptom(symptom):
            cleaned.append(symptom)
    
    # Remove duplicates while preserving order
    seen = set()
    unique = []
    for s in cleaned:
        if s not in seen:
            seen.add(s)
            unique.append(s)
    
    return unique


# ============================================================================
# SYMPTOM GENERATION
# ============================================================================

def generate_symptoms(disease: str, existing_symptoms: Optional[str] = None, 
                     retry_count: int = 0) -> str:
    """
    Generate symptoms using ChatGPT with smart prompting.
    """
    # Count existing valid symptoms
    existing_list = clean_symptom_list(existing_symptoms or "")
    existing_count = len(existing_list)
    
    if existing_count >= MIN_SYMPTOM_COUNT:
        # Already has enough symptoms
        return existing_symptoms or ""
    
    # Build prompt
    if existing_list:
        prompt = f"""You are a medical expert. For the disease "{disease}", I have these symptoms:
{', '.join(existing_list)}

Generate {10 - existing_count} MORE common symptoms that patients typically experience.

IMPORTANT RULES:
1. Return ONLY actual symptoms (what patients feel/experience)
2. DO NOT include lab findings (like "elevated AST", "high white blood cell count")
3. DO NOT include imaging findings (like "enlarged liver", "gallstones visible")
4. DO NOT include the disease name itself
5. Return ONLY a comma-separated list, no explanations

Format: symptom1, symptom2, symptom3"""
    else:
        prompt = f"""You are a medical expert. For the disease "{disease}", generate 10-12 common symptoms.

IMPORTANT RULES:
1. Return ONLY actual symptoms (what patients feel/experience)
2. DO NOT include lab findings (like "elevated AST", "abnormal blood test")
3. DO NOT include imaging findings (like "enlarged organs", "visible stones")
4. DO NOT include the disease name itself
5. Focus on subjective symptoms: pain, nausea, fatigue, etc.
6. Return ONLY a comma-separated list, no explanations

Format: symptom1, symptom2, symptom3"""
    
    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {
                    "role": "system", 
                    "content": "You are a medical expert who provides accurate SYMPTOM information. You never include lab findings, test results, or imaging findings in your symptom lists."
                },
                {"role": "user", "content": prompt}
            ],
            temperature=0.5,  # Lower for more consistent results
            max_tokens=250
        )
        
        generated = response.choices[0].message.content.strip()
        
        # Clean the generated symptoms
        new_symptoms = clean_symptom_list(generated)
        
        # Combine with existing
        all_symptoms = existing_list + new_symptoms
        
        # Remove duplicates
        seen = set()
        unique = []
        for s in all_symptoms:
            if s not in seen:
                seen.add(s)
                unique.append(s)
        
        return ', '.join(unique)
    
    except RateLimitError as e:
        if retry_count < MAX_RETRIES:
            wait_time = 60 * (retry_count + 1)
            print(f"\n  ⚠ Rate limited. Waiting {wait_time}s... (retry {retry_count + 1}/{MAX_RETRIES})")
            time.sleep(wait_time)
            return generate_symptoms(disease, existing_symptoms, retry_count + 1)
        else:
            return existing_symptoms or ""
    
    except Exception as e:
        print(f"\n  ✗ Error for {disease}: {str(e)[:50]}")
        return existing_symptoms or ""


# ============================================================================
# DATA PROCESSING
# ============================================================================

def read_csv_file(filepath: str) -> List[dict]:
    """Read CSV file."""
    with open(filepath, 'r', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def save_csv_file(data: List[dict], filepath: str):
    """Save data to CSV."""
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)
    
    if not data:
        return
    
    with open(filepath, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0].keys()))
        writer.writeheader()
        writer.writerows(data)


def save_log(log_entries: List[str], filepath: str):
    """Save processing log."""
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)
    
    with open(filepath, 'w', encoding='utf-8') as f:
        f.write('\n'.join(log_entries))


def process_data(data: List[dict]) -> tuple[List[dict], List[str]]:
    """
    Main processing function:
    1. Clean all symptom lists (remove noise)
    2. Generate symptoms for diseases with few/no symptoms
    """
    log = []
    log.append("=" * 70)
    log.append("SMART SYMPTOM GENERATION LOG")
    log.append("=" * 70 + "\n")
    
    total = len(data)
    cleaned = 0
    generated = 0
    removed_items = 0
    
    print(f"\nProcessing {total} rows...")
    print("-" * 70)
    
    for idx, row in enumerate(data, 1):
        disease = row.get('Disease', '').strip()
        symptoms = row.get('Symptom', '').strip()
        
        if not disease:
            continue
        
        # STEP 1: Clean existing symptoms
        original_symptoms = symptoms.split(',') if symptoms else []
        cleaned_symptoms = clean_symptom_list(symptoms)
        
        removed = len(original_symptoms) - len(cleaned_symptoms)
        if removed > 0:
            removed_items += removed
            log.append(f"[{idx}] {disease}")
            log.append(f"  Removed {removed} noise items:")
            
            # Log what was removed
            for orig in original_symptoms:
                orig_clean = clean_symptom(orig)
                if orig_clean not in cleaned_symptoms:
                    log.append(f"    ✗ {orig_clean}")
            log.append("")
        
        symptom_count = len(cleaned_symptoms)
        
        # STEP 2: Generate if needed
        needs_generation = symptom_count < MIN_SYMPTOM_COUNT
        
        status = f"[{idx:>4}/{total}] {disease:<45}"
        status += f" ({symptom_count} symptoms) "
        
        if needs_generation:
            print(status + "→ Generating...", end="", flush=True)
            
            existing = ', '.join(cleaned_symptoms) if cleaned_symptoms else None
            new_symptoms = generate_symptoms(disease, existing)
            
            if new_symptoms:
                row['Symptom'] = new_symptoms
                new_count = len(clean_symptom_list(new_symptoms))
                generated += 1
                print(f" ✓ ({new_count} total)")
                
                log.append(f"[{idx}] {disease}")
                log.append(f"  Generated: {symptom_count} → {new_count} symptoms")
                log.append(f"  Result: {new_symptoms}")
                log.append("")
                
                time.sleep(API_DELAY)
            else:
                print(" ✗")
        else:
            # Just update with cleaned symptoms
            row['Symptom'] = ', '.join(cleaned_symptoms)
            cleaned += 1
            print(status + "✓ Cleaned")
    
    print("-" * 70)
    print(f"\n📊 Summary:")
    print(f"  • Total rows: {total}")
    print(f"  • Cleaned only: {cleaned}")
    print(f"  • Generated new symptoms: {generated}")
    print(f"  • Noise items removed: {removed_items}")
    
    log.append("\n" + "=" * 70)
    log.append("SUMMARY")
    log.append("=" * 70)
    log.append(f"Total rows: {total}")
    log.append(f"Cleaned: {cleaned}")
    log.append(f"Generated: {generated}")
    log.append(f"Noise removed: {removed_items}")
    
    return data, log


# ============================================================================
# MAIN
# ============================================================================

def main():
    """Main execution."""
    print("\n" + "=" * 70)
    print(" " * 15 + "Smart Symptom Generator v2.0")
    print("=" * 70)
    print()
    print("Features:")
    print("  ✓ Removes lab findings from symptoms")
    print("  ✓ Removes disease names from symptoms")
    print("  ✓ Generates symptoms for incomplete diseases")
    print("  ✓ Validates and cleans all data")
    print()
    
    # Check input file
    if not os.path.exists(INPUT_FILE):
        print(f"✗ Error: {INPUT_FILE} not found")
        return
    
    # Load data
    print(f"📂 Loading: {INPUT_FILE}")
    data = read_csv_file(INPUT_FILE)
    print(f"✓ Loaded {len(data)} rows\n")
    
    # Quick analysis
    no_symptoms = sum(1 for row in data if not row.get('Symptom', '').strip())
    few_symptoms = sum(
        1 for row in data 
        if 0 < len(clean_symptom_list(row.get('Symptom', ''))) < MIN_SYMPTOM_COUNT
    )
    
    print(f"📊 Dataset analysis:")
    print(f"  • Diseases with 0 symptoms: {no_symptoms}")
    print(f"  • Diseases with < {MIN_SYMPTOM_COUNT} symptoms: {few_symptoms}")
    print(f"  • Will process: {no_symptoms + few_symptoms} rows\n")
    
    if no_symptoms + few_symptoms == 0:
        print("✓ Dataset looks good! No generation needed.")
        return
    
    # Confirm
    response = input("Proceed? (yes/no): ").lower().strip()
    if response not in ['yes', 'y']:
        print("Cancelled.")
        return
    
    # Process
    updated_data, log = process_data(data)
    
    # Save
    print(f"\n💾 Saving results...")
    save_csv_file(updated_data, OUTPUT_FILE)
    save_log(log, LOG_FILE)
    
    print(f"✓ Saved: {OUTPUT_FILE}")
    print(f"✓ Log: {LOG_FILE}")
    print("\n" + "=" * 70)
    print("✓ COMPLETE!")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()