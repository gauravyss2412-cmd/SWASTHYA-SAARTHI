"""
ML Classifier — Classifies illness into broad categories using
a rule-based Naive Bayes approximation (no external ML library required).

Categories: viral | bacterial | chronic | neurological |
            gastrointestinal | cardiovascular | dermatological | unknown
"""

import logging
from typing import List, Dict, Any

logger = logging.getLogger(__name__)


# ─── Category Symptom Profiles ───────────────────────────────────────────────

CATEGORY_PROFILES: Dict[str, Dict[str, float]] = {
    'Viral Infection': {
        'fever': 0.9, 'cough': 0.8, 'body_ache': 0.7,
        'weakness': 0.8, 'runny_nose': 0.6, 'sore_throat': 0.7,
        'chills': 0.6,
    },
    'Bacterial Infection': {
        'fever': 0.85, 'weakness': 0.75, 'abdominal_pain': 0.6,
        'burning_urination': 0.5, 'sore_throat': 0.5,
        'cough': 0.5, 'rash': 0.3,
    },
    'Chronic / Lifestyle Disease': {
        'weakness': 0.7, 'frequent_urination': 0.7,
        'weight_loss': 0.65, 'headache': 0.5,
        'palpitations': 0.6, 'dizziness': 0.5,
    },
    'Neurological': {
        'headache': 0.9, 'dizziness': 0.85, 'confusion': 0.8,
        'seizures': 0.7, 'weakness': 0.6,
    },
    'Gastrointestinal': {
        'nausea': 0.9, 'vomiting': 0.85, 'diarrhea': 0.9,
        'abdominal_pain': 0.9, 'bloating': 0.8,
        'constipation': 0.7, 'appetite_loss': 0.6,
    },
    'Cardiovascular': {
        'chest_pain': 0.9, 'palpitations': 0.85,
        'shortness_of_breath': 0.8, 'dizziness': 0.6,
        'swelling': 0.5,
    },
    'Dermatological / Allergic': {
        'rash': 0.95, 'itching': 0.90, 'swelling': 0.60,
        'runny_nose': 0.4,
    },
    'Respiratory': {
        'shortness_of_breath': 0.90, 'cough': 0.85,
        'wheezing': 0.80, 'chest_pain': 0.60,
        'sore_throat': 0.50,
    },
}

CATEGORY_ICONS = {
    'Viral Infection': '🦠',
    'Bacterial Infection': '🧫',
    'Chronic / Lifestyle Disease': '🫀',
    'Neurological': '🧠',
    'Gastrointestinal': '🫁',
    'Cardiovascular': '❤️',
    'Dermatological / Allergic': '🌿',
    'Respiratory': '🫧',
    'Unknown': '🔍',
}


class MLClassifier:
    """
    Classifies symptom sets into illness categories.
    Uses a dot-product similarity between symptom vector
    and each category's profile vector.
    """

    def __init__(self):
        self.profiles = CATEGORY_PROFILES
        logger.info(f"MLClassifier ready with {len(self.profiles)} categories.")

    def classify(self, symptoms: List[str],
                 user_profile: Dict) -> Dict[str, Any]:
        """
        Returns the predicted illness category with score and icon.
        """
        if not symptoms:
            return {
                'category': 'Unknown',
                'score': 0.0,
                'icon': CATEGORY_ICONS['Unknown'],
                'description': 'No symptoms provided for classification.'
            }

        symptom_set = set(symptoms)
        scores: Dict[str, float] = {}

        for category, profile in self.profiles.items():
            score = 0.0
            for symptom in symptom_set:
                score += profile.get(symptom, 0.02)
            # Normalize by category profile size
            score /= (len(profile) ** 0.5)
            scores[category] = score

        best_category = max(scores, key=lambda c: scores[c])
        best_score = scores[best_category]

        # Normalize to 0–100
        max_possible = sum(sorted(self.profiles[best_category].values(), reverse=True)[:len(symptoms)])
        confidence = min(round((best_score / (max_possible + 1e-9)) * 100, 1), 99.0)

        return {
            'category': best_category,
            'score': confidence,
            'icon': CATEGORY_ICONS.get(best_category, '🔍'),
            'description': self._describe(best_category),
            'all_scores': {
                cat: round(sc, 3) for cat, sc in
                sorted(scores.items(), key=lambda x: x[1], reverse=True)[:4]
            }
        }

    def _describe(self, category: str) -> str:
        descriptions = {
            'Viral Infection': 'Likely caused by a virus. Usually self-limiting; rest and fluids help.',
            'Bacterial Infection': 'Bacterial origin suspected. May require antibiotic treatment.',
            'Chronic / Lifestyle Disease': 'Symptoms consistent with a chronic condition. Requires medical management.',
            'Neurological': 'Neurological involvement indicated. Professional evaluation recommended.',
            'Gastrointestinal': 'GI tract affected. Dietary management and hydration are key.',
            'Cardiovascular': 'Cardiovascular symptoms present. Prompt evaluation is important.',
            'Dermatological / Allergic': 'Skin or allergic condition. Identify and avoid triggers.',
            'Respiratory': 'Respiratory system involved. Monitor breathing and oxygen levels.',
        }
        return descriptions.get(category, 'Requires professional evaluation for accurate categorization.')
