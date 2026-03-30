"""
Symptom Reasoner — First Order Predicate Logic (FOPL) Rule Engine.

Implements a simplified Prolog-like forward-chaining inference engine.
Rules are encoded as: (required_symptoms, optional_symptoms) → disease

Example rule:
  Fever(x) ∧ Cough(x) ∧ BodyAche(x) → Flu(x)
"""

import logging
from typing import List, Dict, Set

logger = logging.getLogger(__name__)


# ─── Rule Base ────────────────────────────────────────────────────────────────
#
# Format: {
#   'disease': (required_symptoms_set, optional_symptoms_set, min_optional)
# }
#
# required: ALL must be present
# optional: at least `min_optional` must be present

RULE_BASE: Dict[str, tuple] = {
    'Influenza': (
        {'fever', 'body_ache'},
        {'cough', 'chills', 'weakness', 'headache', 'sore_throat'},
        2
    ),
    'Common Cold': (
        {'runny_nose', 'sore_throat'},
        {'cough', 'headache', 'weakness', 'fever'},
        1
    ),
    'COVID-19': (
        {'fever'},
        {'cough', 'loss_of_taste', 'shortness_of_breath', 'body_ache', 'weakness'},
        2
    ),
    'Dengue': (
        {'fever', 'body_ache'},
        {'rash', 'headache', 'eye_pain', 'nausea', 'vomiting'},
        2
    ),
    'Malaria': (
        {'fever', 'chills'},
        {'headache', 'weakness', 'nausea', 'vomiting', 'body_ache'},
        2
    ),
    'Typhoid': (
        {'fever', 'weakness'},
        {'abdominal_pain', 'constipation', 'diarrhea', 'rash', 'appetite_loss'},
        2
    ),
    'Pneumonia': (
        {'fever', 'cough', 'shortness_of_breath'},
        {'chest_pain', 'chills', 'weakness'},
        1
    ),
    'Tuberculosis': (
        {'cough', 'weight_loss'},
        {'fever', 'night_sweats', 'weakness', 'bleeding'},
        2
    ),
    'Gastroenteritis': (
        {'nausea', 'diarrhea'},
        {'vomiting', 'abdominal_pain', 'fever', 'weakness'},
        1
    ),
    'Irritable Bowel Syndrome': (
        {'abdominal_pain', 'bloating'},
        {'constipation', 'diarrhea', 'nausea'},
        1
    ),
    'Appendicitis': (
        {'abdominal_pain'},
        {'fever', 'nausea', 'vomiting', 'weakness'},
        2
    ),
    'Migraine': (
        {'headache'},
        {'nausea', 'vomiting', 'dizziness'},
        1
    ),
    'Hypertension': (
        {'headache'},
        {'dizziness', 'chest_pain', 'palpitations', 'weakness'},
        2
    ),
    'Heart Attack': (
        {'chest_pain'},
        {'shortness_of_breath', 'palpitations', 'weakness', 'nausea', 'dizziness'},
        2
    ),
    'Anemia': (
        {'weakness', 'dizziness'},
        {'headache', 'shortness_of_breath', 'palpitations'},
        1
    ),
    'Diabetes (Symptoms)': (
        {'frequent_urination', 'weakness'},
        {'weight_loss', 'appetite_loss', 'dizziness', 'blurred_vision'},
        1
    ),
    'Urinary Tract Infection': (
        {'burning_urination', 'frequent_urination'},
        {'fever', 'abdominal_pain', 'weakness'},
        0
    ),
    'Jaundice / Hepatitis': (
        {'jaundice'},
        {'weakness', 'nausea', 'abdominal_pain', 'fever'},
        1
    ),
    'Allergic Reaction': (
        {'rash', 'itching'},
        {'swelling', 'runny_nose', 'shortness_of_breath'},
        1
    ),
    'Chickenpox': (
        {'rash', 'fever'},
        {'itching', 'weakness', 'headache'},
        1
    ),
    'Meningitis': (
        {'headache', 'fever'},
        {'confusion', 'seizures', 'dizziness', 'rash'},
        2
    ),
    'Stroke': (
        {'confusion', 'dizziness'},
        {'headache', 'weakness', 'seizures'},
        1
    ),
    'Asthma': (
        {'shortness_of_breath', 'wheezing'},
        {'cough', 'chest_pain'},
        1
    ),
}


class SymptomReasoner:
    """
    Forward-chaining rule engine based on FOPL.
    Given a set of detected symptoms, returns all diseases
    whose logical rules are satisfied.
    """

    def __init__(self):
        self.rules = RULE_BASE
        logger.info(f"SymptomReasoner loaded {len(self.rules)} disease rules.")

    def infer_diseases(self, symptoms: List[str]) -> Set[str]:
        """
        Apply FOPL rules to detected symptoms.
        Returns set of disease names whose rules fire.
        """
        symptom_set = set(symptoms)
        matched_diseases = set()

        for disease, (required, optional, min_opt) in self.rules.items():
            if self._rule_fires(symptom_set, required, optional, min_opt):
                matched_diseases.add(disease)
                logger.debug(f"Rule fired: {disease}")

        return matched_diseases

    def get_symptom_explanation(self, disease: str, symptoms: List[str]) -> str:
        """Return a human-readable explanation of why a disease was inferred."""
        if disease not in self.rules:
            return ''

        required, optional, _ = self.rules[disease]
        symptom_set = set(symptoms)

        present_required = required & symptom_set
        present_optional = optional & symptom_set

        parts = []
        if present_required:
            s = ', '.join(s.replace('_', ' ') for s in present_required)
            parts.append(f"Key symptoms: {s}")
        if present_optional:
            s = ', '.join(s.replace('_', ' ') for s in present_optional)
            parts.append(f"Supporting symptoms: {s}")

        return '. '.join(parts) + '.'

    def get_missing_symptoms(self, disease: str, symptoms: List[str]) -> List[str]:
        """Return symptoms that would strengthen the diagnosis."""
        if disease not in self.rules:
            return []

        required, optional, _ = self.rules[disease]
        symptom_set = set(symptoms)
        missing = (required | optional) - symptom_set
        return [s.replace('_', ' ') for s in list(missing)[:3]]

    # ─── Private ─────────────────────────────────────────────────────────────

    def _rule_fires(self, symptom_set: Set[str],
                    required: Set[str],
                    optional: Set[str],
                    min_optional: int) -> bool:
        """
        A rule fires if:
        - ALL required symptoms are present, AND
        - At least `min_optional` of the optional symptoms are present
        """
        if not required.issubset(symptom_set):
            return False
        optional_count = len(optional & symptom_set)
        return optional_count >= min_optional
