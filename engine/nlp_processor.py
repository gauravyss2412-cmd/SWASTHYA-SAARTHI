"""
NLP Processor — Extracts symptoms from natural language input.
Supports English and Hindi symptom descriptions.
"""

import re
import logging
from typing import List, Dict, Any

logger = logging.getLogger(__name__)


# ─── Symptom Lexicon ──────────────────────────────────────────────────────────

SYMPTOM_LEXICON = {
    # Fever family
    'fever': ['fever', 'bukhar', 'temperature', 'high temp', 'feeling hot', 'pyrexia', 'feverish', 'tez bukhar'],
    'chills': ['chills', 'shivering', 'kaanpna', 'cold chills', 'rigors', 'thithurana'],
    'night_sweats': ['night sweats', 'raat ko paseena', 'sweating at night'],

    # Respiratory
    'cough': ['cough', 'khansi', 'dry cough', 'wet cough', 'khasi', 'coughing'],
    'sore_throat': ['sore throat', 'gale mein dard', 'throat pain', 'difficulty swallowing', 'gullet pain'],
    'runny_nose': ['runny nose', 'naak bahna', 'nasal discharge', 'stuffy nose', 'congestion'],
    'shortness_of_breath': ['shortness of breath', 'breathlessness', 'saans lene mein takleef',
                            'difficulty breathing', 'dyspnea', 'can\'t breathe'],
    'chest_pain': ['chest pain', 'seene mein dard', 'chest tightness', 'chest pressure', 'chest discomfort'],
    'wheezing': ['wheezing', 'saans ki awaaz', 'whistling breathing'],

    # Head / Neuro
    'headache': ['headache', 'sir dard', 'sirdard', 'head pain', 'migraine', 'cephalalgia'],
    'dizziness': ['dizzy', 'dizziness', 'chakkar', 'vertigo', 'lightheaded', 'spinning'],
    'confusion': ['confusion', 'bewildered', 'disoriented', 'memory loss', 'forgetfulness'],
    'seizures': ['seizure', 'fits', 'convulsions', 'epilepsy', 'dora'],

    # Gastrointestinal
    'nausea': ['nausea', 'ji machlana', 'feel like vomiting', 'queasiness', 'sick feeling'],
    'vomiting': ['vomiting', 'ulti', 'throwing up', 'vomit'],
    'diarrhea': ['diarrhea', 'loose motions', 'dast', 'watery stools', 'frequent stools'],
    'constipation': ['constipation', 'kabz', 'no bowel movement', 'hard stools'],
    'abdominal_pain': ['stomach pain', 'abdominal pain', 'pet dard', 'belly pain', 'cramps', 'stomach ache'],
    'bloating': ['bloating', 'gas', 'pet phoolna', 'acidity', 'indigestion'],

    # Skin
    'rash': ['rash', 'skin rash', 'daane', 'red spots', 'urticaria', 'hives', 'eruption'],
    'itching': ['itching', 'khujli', 'pruritus', 'skin itch'],
    'jaundice': ['jaundice', 'piliya', 'yellow skin', 'yellow eyes', 'yellowish'],

    # Musculoskeletal
    'body_ache': ['body ache', 'badan dard', 'muscle pain', 'myalgia', 'joint pain', 'arthralgia'],
    'weakness': ['weakness', 'kamzori', 'fatigue', 'tiredness', 'exhaustion', 'lethargy', 'थकान'],
    'back_pain': ['back pain', 'kamar dard', 'lower back pain', 'lumbar pain'],

    # Eyes / ENT
    'red_eyes': ['red eyes', 'aankhein laal', 'eye redness', 'conjunctivitis', 'pink eye'],
    'eye_pain': ['eye pain', 'aankhon mein dard', 'eye irritation'],
    'loss_of_taste': ['loss of taste', 'taste gone', 'swad nahi', 'anosmia', 'can\'t smell'],
    'ear_pain': ['ear pain', 'kaan dard', 'earache'],

    # Cardiovascular
    'palpitations': ['palpitations', 'dil ki dhadkan', 'heart racing', 'irregular heartbeat', 'tachycardia'],
    'swelling': ['swelling', 'sujan', 'edema', 'puffiness'],

    # Urinary
    'burning_urination': ['burning urination', 'peshab mein jalan', 'painful urination', 'dysuria'],
    'frequent_urination': ['frequent urination', 'baar baar peshab', 'polyuria'],

    # Other
    'weight_loss': ['weight loss', 'wajan kam', 'losing weight', 'unintentional weight loss'],
    'appetite_loss': ['no appetite', 'bhookh nahi', 'loss of appetite', 'anorexia'],
    'bleeding': ['bleeding', 'khoon ana', 'hemorrhage', 'blood in stool', 'blood in urine'],
}

# Flatten for fast lookup
_SYMPTOM_MAP: Dict[str, str] = {}
for canonical, aliases in SYMPTOM_LEXICON.items():
    for alias in aliases:
        _SYMPTOM_MAP[alias.lower()] = canonical


# ─── Follow-up Question Templates ────────────────────────────────────────────

FOLLOWUP_TEMPLATES = {
    'fever': [
        'How long have you had the fever? (e.g., 1 day, 3 days)',
        'What is your current temperature reading?',
        'Does the fever come and go, or is it continuous?',
    ],
    'cough': [
        'Is your cough dry or producing mucus/phlegm?',
        'How long have you been coughing?',
        'Do you cough more at night or during the day?',
    ],
    'chest_pain': [
        'Is the chest pain sharp, dull, or pressure-like?',
        'Does the pain radiate to your arm, jaw, or back?',
        'Did the pain start suddenly or gradually?',
    ],
    'headache': [
        'Is the headache on one side or both sides?',
        'Is it throbbing, dull, or like pressure?',
        'Do you have sensitivity to light or sound?',
    ],
    'abdominal_pain': [
        'Where exactly is the pain — upper, lower, left, right?',
        'Is the pain constant or does it come in waves?',
        'Have you noticed any change in bowel habits?',
    ],
    'shortness_of_breath': [
        'Does breathing difficulty occur at rest or only with activity?',
        'Did it start suddenly?',
        'Do you have any known heart or lung conditions?',
    ],
    'default': [
        'When did these symptoms first start?',
        'Have you been in contact with anyone who was sick recently?',
        'Do you have any chronic medical conditions (diabetes, hypertension, asthma)?',
    ]
}


class NLPProcessor:
    """
    Processes natural language symptom input:
    - Tokenizes and normalizes text
    - Extracts symptom entities using lexicon matching
    - Detects language (Hindi vs English)
    - Generates contextual follow-up questions
    """

    def __init__(self):
        self.known_symptoms = list(SYMPTOM_LEXICON.keys())
        logger.info(f"NLPProcessor ready with {len(self.known_symptoms)} symptom categories.")

    def extract_symptoms(self, text: str) -> Dict[str, Any]:
        """Extract canonical symptoms from raw text."""
        normalized = self._normalize(text)
        tokens = self._tokenize(normalized)
        language = self._detect_language(text)
        symptoms = self._match_symptoms(normalized, tokens)

        return {
            'symptoms': list(set(symptoms)),
            'language': language,
            'token_count': len(tokens),
            'normalized': normalized,
        }

    def generate_followup_questions(self, symptoms: List[str],
                                    answers: Dict) -> List[str]:
        """Generate adaptive follow-up questions based on current symptoms."""
        questions = []
        answered = set(answers.keys())

        for symptom in symptoms:
            if symptom in FOLLOWUP_TEMPLATES and symptom not in answered:
                questions.extend(FOLLOWUP_TEMPLATES[symptom][:1])
            if len(questions) >= 4:
                break

        if not questions:
            questions = FOLLOWUP_TEMPLATES['default'][:2]

        return questions

    def get_known_symptoms(self) -> List[str]:
        """Return known symptom list for autocomplete."""
        all_symptoms = []
        for canonical, aliases in SYMPTOM_LEXICON.items():
            all_symptoms.append(canonical.replace('_', ' '))
            all_symptoms.extend(aliases[:2])
        return sorted(set(all_symptoms))

    # ─── Private Helpers ─────────────────────────────────────────────────────

    def _normalize(self, text: str) -> str:
        """Lowercase, strip punctuation, normalize whitespace."""
        text = text.lower()
        text = re.sub(r'[^\w\s\u0900-\u097F]', ' ', text)  # keep Devanagari
        text = re.sub(r'\s+', ' ', text).strip()
        return text

    def _tokenize(self, text: str) -> List[str]:
        """Simple whitespace tokenizer with bigram/trigram support."""
        words = text.split()
        tokens = list(words)
        # Add bigrams
        for i in range(len(words) - 1):
            tokens.append(f"{words[i]} {words[i+1]}")
        # Add trigrams
        for i in range(len(words) - 2):
            tokens.append(f"{words[i]} {words[i+1]} {words[i+2]}")
        return tokens

    def _match_symptoms(self, text: str, tokens: List[str]) -> List[str]:
        """Match tokens against the symptom lexicon."""
        matched = []

        # Direct token match
        for token in tokens:
            if token in _SYMPTOM_MAP:
                matched.append(_SYMPTOM_MAP[token])

        # Substring match for missed cases
        if not matched:
            for alias, canonical in _SYMPTOM_MAP.items():
                if alias in text:
                    matched.append(canonical)

        return list(set(matched))

    def _detect_language(self, text: str) -> str:
        """Detect if text is primarily Hindi or English."""
        hindi_chars = len(re.findall(r'[\u0900-\u097F]', text))
        return 'hi' if hindi_chars > 3 else 'en'
