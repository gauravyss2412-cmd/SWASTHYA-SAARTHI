"""
Bayesian Engine — Probabilistic Disease Ranking.

Implements Bayes' theorem:
  P(Disease | Symptoms) ∝ P(Symptoms | Disease) × P(Disease)

Uses a symptom-disease conditional probability table derived from
epidemiological literature and clinical datasets.
"""

import math
import logging
from typing import List, Dict, Any

logger = logging.getLogger(__name__)


# ─── Prior Probabilities P(Disease) ──────────────────────────────────────────
# Approximate prevalence in Indian population context

DISEASE_PRIORS: Dict[str, float] = {
    'Common Cold':            0.25,
    'Influenza':              0.12,
    'COVID-19':               0.08,
    'Gastroenteritis':        0.10,
    'Migraine':               0.07,
    'Hypertension':           0.09,
    'Dengue':                 0.05,
    'Malaria':                0.04,
    'Typhoid':                0.04,
    'Urinary Tract Infection':0.05,
    'Anemia':                 0.06,
    'Allergic Reaction':      0.05,
    'Pneumonia':              0.03,
    'Appendicitis':           0.02,
    'Tuberculosis':           0.02,
    'Heart Attack':           0.01,
    'Stroke':                 0.01,
    'Chickenpox':             0.02,
    'Meningitis':             0.005,
    'Asthma':                 0.04,
    'Jaundice / Hepatitis':   0.02,
    'Irritable Bowel Syndrome':0.03,
    'Diabetes (Symptoms)':    0.04,
}


# ─── Likelihood P(Symptom | Disease) ─────────────────────────────────────────
# Values are approximate conditional probabilities [0, 1]

LIKELIHOOD_TABLE: Dict[str, Dict[str, float]] = {
    'Common Cold': {
        'runny_nose': 0.90, 'sore_throat': 0.80, 'cough': 0.70,
        'headache': 0.40, 'fever': 0.30, 'weakness': 0.35,
        'body_ache': 0.20,
    },
    'Influenza': {
        'fever': 0.90, 'body_ache': 0.85, 'chills': 0.75,
        'weakness': 0.80, 'headache': 0.70, 'cough': 0.65,
        'sore_throat': 0.50, 'runny_nose': 0.40,
    },
    'COVID-19': {
        'fever': 0.80, 'cough': 0.70, 'loss_of_taste': 0.65,
        'shortness_of_breath': 0.50, 'weakness': 0.75, 'body_ache': 0.60,
        'headache': 0.55, 'diarrhea': 0.25,
    },
    'Dengue': {
        'fever': 0.95, 'body_ache': 0.90, 'headache': 0.80,
        'rash': 0.50, 'eye_pain': 0.55, 'nausea': 0.60,
        'vomiting': 0.45, 'weakness': 0.70,
    },
    'Malaria': {
        'fever': 0.95, 'chills': 0.85, 'headache': 0.75,
        'body_ache': 0.70, 'nausea': 0.55, 'vomiting': 0.50,
        'weakness': 0.80,
    },
    'Typhoid': {
        'fever': 0.95, 'weakness': 0.85, 'abdominal_pain': 0.70,
        'constipation': 0.55, 'rash': 0.30, 'appetite_loss': 0.75,
        'headache': 0.65,
    },
    'Pneumonia': {
        'fever': 0.85, 'cough': 0.90, 'shortness_of_breath': 0.80,
        'chest_pain': 0.60, 'chills': 0.65, 'weakness': 0.75,
        'body_ache': 0.50,
    },
    'Gastroenteritis': {
        'nausea': 0.90, 'vomiting': 0.85, 'diarrhea': 0.90,
        'abdominal_pain': 0.80, 'fever': 0.50, 'weakness': 0.60,
    },
    'Migraine': {
        'headache': 0.95, 'nausea': 0.70, 'vomiting': 0.50,
        'dizziness': 0.55,
    },
    'Hypertension': {
        'headache': 0.65, 'dizziness': 0.60, 'chest_pain': 0.40,
        'palpitations': 0.35, 'weakness': 0.40,
    },
    'Heart Attack': {
        'chest_pain': 0.90, 'shortness_of_breath': 0.80,
        'palpitations': 0.70, 'weakness': 0.75, 'nausea': 0.50,
        'dizziness': 0.55,
    },
    'Urinary Tract Infection': {
        'burning_urination': 0.95, 'frequent_urination': 0.90,
        'fever': 0.45, 'abdominal_pain': 0.50, 'weakness': 0.35,
    },
    'Anemia': {
        'weakness': 0.90, 'dizziness': 0.75, 'shortness_of_breath': 0.60,
        'headache': 0.50, 'palpitations': 0.45,
    },
    'Allergic Reaction': {
        'rash': 0.90, 'itching': 0.95, 'swelling': 0.70,
        'runny_nose': 0.60, 'shortness_of_breath': 0.40,
    },
    'Tuberculosis': {
        'cough': 0.90, 'weight_loss': 0.85, 'night_sweats': 0.80,
        'fever': 0.70, 'weakness': 0.85, 'bleeding': 0.40,
    },
    'Appendicitis': {
        'abdominal_pain': 0.95, 'fever': 0.70, 'nausea': 0.75,
        'vomiting': 0.65, 'weakness': 0.50,
    },
    'Jaundice / Hepatitis': {
        'jaundice': 0.95, 'weakness': 0.80, 'nausea': 0.70,
        'abdominal_pain': 0.65, 'fever': 0.55, 'appetite_loss': 0.75,
    },
    'Meningitis': {
        'headache': 0.90, 'fever': 0.85, 'confusion': 0.70,
        'seizures': 0.45, 'dizziness': 0.60, 'rash': 0.30,
    },
    'Stroke': {
        'confusion': 0.85, 'dizziness': 0.80, 'headache': 0.70,
        'weakness': 0.85, 'seizures': 0.40,
    },
    'Chickenpox': {
        'rash': 0.95, 'fever': 0.80, 'itching': 0.90,
        'weakness': 0.60, 'headache': 0.50,
    },
    'Asthma': {
        'shortness_of_breath': 0.90, 'wheezing': 0.85,
        'cough': 0.80, 'chest_pain': 0.55,
    },
    'Irritable Bowel Syndrome': {
        'abdominal_pain': 0.90, 'bloating': 0.85,
        'constipation': 0.60, 'diarrhea': 0.65, 'nausea': 0.45,
    },
    'Diabetes (Symptoms)': {
        'frequent_urination': 0.85, 'weakness': 0.80,
        'weight_loss': 0.70, 'appetite_loss': 0.60, 'dizziness': 0.45,
    },
}

# Default likelihood when symptom is NOT in the disease's table
DEFAULT_LIKELIHOOD = 0.05
# Age risk modifiers
AGE_RISK = {
    'Heart Attack': {'min_age': 40, 'multiplier': 2.0},
    'Stroke': {'min_age': 45, 'multiplier': 1.8},
    'Hypertension': {'min_age': 35, 'multiplier': 1.5},
    'Diabetes (Symptoms)': {'min_age': 30, 'multiplier': 1.4},
}


class BayesianEngine:
    """
    Computes P(Disease | Symptoms) using Naive Bayes with log-space arithmetic
    to avoid numerical underflow with many symptoms.
    """

    def __init__(self):
        self.priors = DISEASE_PRIORS
        self.likelihoods = LIKELIHOOD_TABLE
        logger.info(f"BayesianEngine ready with {len(self.priors)} diseases.")

    def calculate_probabilities(
            self,
            symptoms: List[str],
            user_profile: Dict) -> List[Dict[str, Any]]:
        """
        Returns list of diseases ranked by posterior probability.
        Each entry: {disease, probability, confidence_band, description}
        """
        if not symptoms:
            return []

        age = user_profile.get('age', 30)
        log_posteriors = {}

        for disease, prior in self.priors.items():
            log_post = math.log(prior + 1e-9)

            for symptom in symptoms:
                likelihood = self.likelihoods.get(disease, {}).get(
                    symptom, DEFAULT_LIKELIHOOD
                )
                log_post += math.log(likelihood + 1e-9)

            # Apply age modifier
            if disease in AGE_RISK:
                ar = AGE_RISK[disease]
                if age >= ar['min_age']:
                    log_post += math.log(ar['multiplier'])

            log_posteriors[disease] = log_post

        # Softmax normalization to get proper probabilities
        max_log = max(log_posteriors.values())
        exp_vals = {d: math.exp(v - max_log) for d, v in log_posteriors.items()}
        total = sum(exp_vals.values())
        probabilities = {d: v / total for d, v in exp_vals.items()}

        # Sort and annotate
        ranked = sorted(probabilities.items(), key=lambda x: x[1], reverse=True)
        results = []
        for disease, prob in ranked[:10]:
            results.append({
                'disease': disease,
                'probability': round(prob * 100, 1),
                'confidence_band': self._confidence_band(prob),
                'description': self._get_description(disease),
            })

        return results

    def _confidence_band(self, prob: float) -> str:
        if prob > 0.30:
            return 'High'
        elif prob > 0.10:
            return 'Moderate'
        elif prob > 0.03:
            return 'Low'
        else:
            return 'Very Low'

    def _get_description(self, disease: str) -> str:
        descriptions = {
            'Influenza': 'Viral infection affecting respiratory system. Typically seasonal.',
            'Common Cold': 'Mild viral infection of the upper respiratory tract.',
            'COVID-19': 'Respiratory illness caused by SARS-CoV-2 virus.',
            'Dengue': 'Mosquito-borne viral disease common in tropical regions.',
            'Malaria': 'Parasitic disease transmitted by Anopheles mosquitoes.',
            'Typhoid': 'Bacterial infection caused by Salmonella typhi via contaminated food/water.',
            'Pneumonia': 'Infection causing inflammation in one or both lungs.',
            'Gastroenteritis': 'Inflammation of the stomach and intestines, often from infection.',
            'Migraine': 'Neurological condition characterized by intense recurring headaches.',
            'Hypertension': 'Chronically elevated blood pressure requiring management.',
            'Heart Attack': 'Blockage of blood supply to heart muscle — requires emergency care.',
            'Tuberculosis': 'Bacterial lung infection; contagious and requires long-term treatment.',
            'Appendicitis': 'Inflammation of appendix; may require urgent surgery.',
            'Anemia': 'Insufficient red blood cells or hemoglobin in the blood.',
            'Allergic Reaction': 'Immune response to allergens causing various symptoms.',
            'Jaundice / Hepatitis': 'Liver condition causing yellowing of skin/eyes.',
            'Meningitis': 'Inflammation of membranes surrounding the brain — potentially serious.',
            'Stroke': 'Disruption of blood supply to the brain — emergency condition.',
            'Chickenpox': 'Highly contagious viral infection with characteristic rash.',
            'Asthma': 'Chronic respiratory condition causing breathing difficulty.',
            'Urinary Tract Infection': 'Bacterial infection affecting the urinary system.',
            'Irritable Bowel Syndrome': 'Chronic gut disorder affecting the large intestine.',
            'Diabetes (Symptoms)': 'High blood sugar symptoms suggesting possible diabetes.',
        }
        return descriptions.get(disease, 'A medical condition requiring professional evaluation.')
