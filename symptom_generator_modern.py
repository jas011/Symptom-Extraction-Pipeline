#!/usr/bin/env python3
"""
Modern version using OpenAI Python SDK 1.0+
Script to generate symptoms for diseases using ChatGPT API.
"""

import csv
import os
from pathlib import Path
import time
from typing import Optional
from openai import OpenAI, APIError, RateLimitError

# Initialize OpenAI client (automatically uses OPENAI_API_KEY env var)

API_KEY          = ""   # ← paste your key
MODEL            = "gpt-4o-mini"                # cheapest + fast model
MIN_SYMPTOM_FREQ = 2
SLEEP_BETWEEN    = 0.3   # seconds between calls

def load_openai():
    print("Initializing OpenAI client...")

    client = OpenAI(api_key=API_KEY)

    # Quick connection test
    print("Testing connection...")
    try:
        test = client.chat.completions.create(
            model      = MODEL,
            max_tokens = 10,
            messages   = [{"role": "user", "content": "hi"}]
        )
        print(f"Connection test passed ✓")
        print(f"Model : {MODEL}\n")
    except Exception as e:
        print(f"Connection test FAILED: {e}")
        print("\nPossible reasons:")
        print("  1. Invalid API key")
        print("  2. No credits on account")
        print("  3. Wrong model name")
        exit()

    return client

client = load_openai()

# Configuration
INPUT_FILE = 'index.csv'
OUTPUT_FILE = 'outputs/index_with_generated_symptoms.csv'
BATCH_SIZE = 5
API_DELAY = 1
MAX_RETRIES = 3


def read_csv_file(filepath: str) -> list[dict]:
    """Read the CSV file and return as list of dictionaries."""
    data = []
    with open(filepath, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            data.append(row)
    return data


def has_symptoms(row: dict) -> bool:
    """Check if a row has symptoms."""
    symptom = row.get('Symptom', '').strip()
    return len(symptom) > 0


def generate_symptoms(disease: str, existing_symptoms: Optional[str] = None, retry_count: int = 0) -> str:
    """
    Use ChatGPT to generate symptoms for a disease.
    
    Args:
        disease: Name of the disease
        existing_symptoms: Optional existing symptoms to expand upon
        retry_count: Current retry attempt
    
    Returns:
        Comma-separated list of symptoms
    """
    if existing_symptoms:
        prompt = f"""You are a medical expert. For the disease "{disease}", the existing symptoms are: "{existing_symptoms}". 
        
Please generate 5-10 additional realistic symptoms that commonly occur with this disease. 
Return ONLY a comma-separated list of symptoms (no explanations or additional text).
Format: symptom1, symptom2, symptom3, ..."""
    else:
        prompt = f"""You are a medical expert. For the disease "{disease}", generate a comprehensive list of 10-15 common symptoms.
        
Return ONLY a comma-separated list of symptoms (no explanations or additional text).
Format: symptom1, symptom2, symptom3, ..."""

    try:
        response = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "system", "content": "You are a medical expert who provides accurate symptom information."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.7,
            max_tokens=200
        )
        return response.choices[0].message.content.strip()
    
    except RateLimitError as e:
        if retry_count < MAX_RETRIES:
            print(f"  ⚠ Rate limited. Waiting 60 seconds... (retry {retry_count + 1}/{MAX_RETRIES})")
            time.sleep(60)
            return generate_symptoms(disease, existing_symptoms, retry_count + 1)
        else:
            print(f"  ✗ Failed after {MAX_RETRIES} retries: {str(e)}")
            return ""
    
    except APIError as e:
        print(f"  ✗ API error for {disease}: {str(e)}")
        return ""
    
    except Exception as e:
        print(f"  ✗ Unexpected error for {disease}: {str(e)}")
        return ""


def process_data(data: list[dict]) -> list[dict]:
    """
    Process the data and generate missing symptoms.
    """
    total_rows = len(data)
    rows_processed = 0
    rows_generated = 0
    
    print(f"Processing {total_rows} rows...")
    print("-" * 70)
    
    for idx, row in enumerate(data, 1):
        disease = row.get('Disease', '').strip()
        symptoms = row.get('Symptom', '').strip()
        
        # Generate symptoms if missing
        if not has_symptoms(row) and disease:
            print(f"[{idx:>4}/{total_rows}] Generating symptoms for: {disease:<40}", end="", flush=True)
            generated = generate_symptoms(disease)
            if generated:
                row['Symptom'] = generated
                rows_generated += 1
                print(" ✓")
                time.sleep(API_DELAY)
            else:
                print(" ✗ (skipped)")
        
        rows_processed += 1
    
    print("-" * 70)
    print(f"\n✓ Processing complete!")
    print(f"  • Total rows processed: {rows_processed}")
    print(f"  • Symptoms generated: {rows_generated}")
    print(f"  • Success rate: {(rows_generated/rows_processed*100):.1f}%" if rows_processed > 0 else "")
    
    return data


def save_csv_file(data: list[dict], filepath: str, fieldnames: Optional[list] = None):
    """Save the data to a CSV file."""
    if not data:
        print("No data to save")
        return
    
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)
    
    if fieldnames is None:
        fieldnames = list(data[0].keys())
    
    with open(filepath, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(data)
    
    file_size = os.path.getsize(filepath)
    print(f"✓ Saved to: {filepath}")
    print(f"  File size: {file_size:,} bytes")





def count_missing_symptoms(data: list[dict]) -> int:
    """Count rows with missing symptoms."""
    return sum(1 for row in data if not has_symptoms(row) and row.get('Disease', '').strip())


def main():
    """Main execution function."""
    print("\n" + "=" * 70)
    print(" " * 15 + "Disease Symptom Generator (ChatGPT)")
    print("=" * 70)
    
    # Validate API key
    
    print()
    
    # Check input file
    if not os.path.exists(INPUT_FILE):
        print(f"✗ Error: Input file not found: {INPUT_FILE}")
        print("=" * 70 + "\n")
        return
    
    print(f"📂 Reading: {INPUT_FILE}")
    data = read_csv_file(INPUT_FILE)
    print(f"✓ Loaded {len(data)} rows\n")
    
    # Check for missing symptoms
    missing = count_missing_symptoms(data)
    if missing == 0:
        print("✓ No missing symptoms found. Dataset is complete!")
        print("=" * 70 + "\n")
        return
    
    print(f"⚠ Found {missing} rows with missing symptoms\n")
    
    # Ask for confirmation
    response = input("Proceed with generating symptoms? (yes/no): ").lower().strip()
    if response not in ['yes', 'y']:
        print("Cancelled.")
        print("=" * 70 + "\n")
        return
    
    print()
    
    # Process with ChatGPT
    updated_data = process_data(data)
    print()
    
    # Save results
    save_csv_file(updated_data, OUTPUT_FILE)
    print()
    print("=" * 70)
    print("✓ Done! Check the output file for your updated dataset.")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
