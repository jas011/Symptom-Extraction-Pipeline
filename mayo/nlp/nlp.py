import nltk

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer


import string
import re

from .StopWordCollection import CUSTOM_STOPWORDS

# nltk.download('wordnet')
# nltk.download('punkt_tab')
# nltk.download('punkt')
# nltk.download('stopwords')



def Preprocessing(text):
    # text = fix_text_FIRST(text)
    # sentence = split_sentences(text)
    return full_preprocessing_pipeline(text)


def fix_text_FIRST(raw_text):
    """This must run BEFORE everything else"""
    text = raw_text
    
    # Fix \r\n FIRST
    text = text.replace("\\r\\n", " ")
    text = text.replace("\r\n", " ")
    text = text.replace("\r", " ")
    text = text.replace("\n", " ")
    
    # Fix missing spaces between lower→upper BEFORE lowercasing
    # "ofAFibmay" → "of AFib may"
    # MUST happen before lowercase or you lose the signal
    text = re.sub(r'([a-z])([A-Z])', r'\1 \2', text)
    
    # Fix period-capital gluing
    # "persistentThe" → "persistent The"
    text = re.sub(r'([a-zA-Z])([A-Z][a-z])', r'\1 \2', text)
    
    # NOW lowercase
    text = text.lower()
    
    # Fix period gluing after lowercase
    # "persistent.the" → "persistent the"
    text = re.sub(r'([a-z])\.([a-z])', r'\1 \2', text)
    
    # Collapse multiple spaces
    text = re.sub(r' +', ' ', text)
    
    return text.strip()

def split_sentences(text):
    """
    Split cleaned text into sentences before stopword removal.
    This prevents cross-sentence word merging.
    """
    # Split on periods, newlines, semicolons
    sentences = re.split(r'[.\n;]+', text)
    # Clean each sentence
    sentences = [s.strip() for s in sentences if len(s.strip()) > 5]
    return sentences

def is_valid_extraction(symptoms_list):
    """
    Check if extraction produced meaningful results.
    Flags rows like Row 3 that had no real symptoms.
    """
    if len(symptoms_list) == 0:
        return False, "no_symptoms_found"
    if len(symptoms_list) == 1 and len(symptoms_list[0]) < 4:
        return False, "too_sparse"
    return True, "ok"

def full_preprocessing_pipeline(raw_text):
    """
    Correct order — every step depends on previous ones
    """

    # ── STAGE 1: Fix encoding and spaces FIRST ─────────────────
    text = raw_text
    text = text.replace("\\r\\n", " ").replace("\r\n", " ")
    text = text.replace("\r", " ").replace("\n", " ")
    text = re.sub(r'([a-z])([A-Z])', r'\1 \2', text)   # camelCase fix

    # ── STAGE 2: Lowercase ──────────────────────────────────────
 # THIS must happen BEFORE lowercase
    # "AFibmay" → "A Fib may" while A and F are still uppercase
    text = re.sub(r'([A-Z]+)([A-Z][a-z])', r'\1 \2', text)
    
    # NOW lowercase
    text = text.lower()

    # ── STAGE 3: Fix post-lowercase gluing ─────────────────────
    text = re.sub(r'([a-z])\.([a-z])', r'\1 \2', text)
    text = re.sub(r'([a-z]),([a-z])', r'\1 \2', text)

    # ── STAGE 4: Remove punctuation (keep hyphens) ─────────────
    text = re.sub(r'[^\w\s\-]', ' ', text)
    text = re.sub(r' +', ' ', text).strip()

    # ── STAGE 5: Split into sentences ──────────────────────────
    sentences = split_sentences(text)

    # ── STAGE 6: Remove stopwords per sentence ─────────────────
    cleaned_sentences = []
    for sentence in sentences:
        tokens = sentence.split()
        tokens = [t for t in tokens if t not in CUSTOM_STOPWORDS]
        tokens = [t for t in tokens if len(t) > 2]  # remove 1-2 char tokens
        if tokens:
            cleaned_sentences.append(tokens)

    # ── STAGE 7: Build n-grams per sentence ────────────────────
    all_ngrams = []
    for tokens in cleaned_sentences:
        # Unigrams
        unigrams = tokens
        # Bigrams
        bigrams  = [f"{tokens[i]}_{tokens[i+1]}" 
                    for i in range(len(tokens)-1)]
        # Trigrams
        trigrams = [f"{tokens[i]}_{tokens[i+1]}_{tokens[i+2]}" 
                    for i in range(len(tokens)-2)]
        
        all_ngrams.extend(unigrams + bigrams + trigrams)

    return all_ngrams
# ```

# ---

# # What Your Output Should Look Like After Fixes
# ```
# Row 0 (AFib) — BEFORE (your current output):
#   "ofafibmay include feelings fast flutter pound heartbeat 
#    call palpitations persistentthe irregular heartbeat..."

# Row 0 (AFib) — AFTER fixes:
#   Tokens: ["fast", "flutter", "pound", "heartbeat", "palpitations",
#            "chest", "pain", "dizziness", "fatigue", "lightheadedness",
#            "shortness", "breath", "weakness"]
           
#   Bigrams: ["fast_flutter", "flutter_pound", "pound_heartbeat",
#             "chest_pain", "shortness_breath"]
            
#   Trigrams: ["fast_flutter_pound", "shortness_of_breath"]
# ```

# ---

# # Action Plan

# Fix your preprocessing in this exact order:
# ```
# 1. Move space-fixing BEFORE lowercasing
# 2. Add sentence splitting BEFORE stopword removal  
# 3. Expand your stopword list with the medical noise words
# 4. Add the empty-row handler
# 5. Run on your 5 sample rows again
# 6. Share the new output