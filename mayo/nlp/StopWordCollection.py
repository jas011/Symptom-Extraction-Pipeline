import nltk
from nltk.corpus import stopwords

nltk.download('stopwords')

# Start with standard stopwords
base_stopwords = set(stopwords.words('english'))

# Remove medical negations — these matter
base_stopwords -= {"no", "not", "without", "never", "only", "above", "below"}

# Add domain-specific noise words for your Mayo data
medical_noise = {
    # Timing words
    "usually", "often", "sometimes", "occasionally", "frequently",
    "typically", "generally", "commonly", "rarely", "suddenly",
    "gradually", "slowly", "quickly", "immediately", "eventually",
    "minutes", "hours", "days", "weeks", "months", "years",
    
    # Instruction words  
    "called", "known", "also", "include", "includes", "including",
    "example", "examples", "such", "like", "type", "types", "form",
    "forms", "kind", "kinds", "occur", "occurs", "happen", "happens",
    
    # Mayo-specific boilerplate
    "symptoms", "symptom", "condition", "conditions", "disease",
    "disorder", "people", "person", "patient", "patients",
    "body", "area", "areas", "side", "sides",
    "may", "might", "can", "could", "would", "should",
    "need", "needs", "needed", "require", "requires",
    "cause", "causes", "caused", "due", "result", "results",
    "treatment", "treat", "treated", "medicine", "medication",
    "doctor", "medical", "health", "care",
    
    # Filler
    "make", "makes", "made", "become", "becomes", "became",
    "go", "goes", "went", "come", "comes", "came",
    "get", "gets", "got", "feel", "feels", "felt",
    "show", "shows", "start", "starts", "begin", "begins",
}

CUSTOM_STOPWORDS = base_stopwords | medical_noise