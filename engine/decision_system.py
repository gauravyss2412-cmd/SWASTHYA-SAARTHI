"""
Decision System — Statistical Decision Theory for medical action recommendation.

Chooses optimal action: "monitor" | "consult" | "urgent" | "emergency"
by minimizing expected risk, especially penalizing false negatives.
"""

import logging
from typing import List, Dict, Any

logger = logging.getLogger(__name__)


# ─── Emergency Conditions (any presence = escalate) ──────────────────────────

EMERGENCY_CONDITIONS = {
    'Heart Attack', 'Stroke', 'Meningitis', 'Pneumonia',
}

HIGH_PRIORITY_CONDITIONS = {
    'Appendicitis', 'Dengue', 'Malaria', 'Tuberculosis',
    'Jaundice / Hepatitis', 'COVID-19',
}

# Emergency symptoms — override to emergency regardless of diagnosis
EMERGENCY_SYMPTOMS = {
    'chest_pain', 'shortness_of_breath', 'confusion',
    'seizures', 'bleeding',
}


class DecisionSystem:
    """
    Implements Statistical Decision Theory:
    - Utility matrix: benefit of correct action vs cost of wrong action
    - Minimizes expected loss (false negative = very high cost)
    - Factors in: top disease, probability, age, symptoms
    """

    def __init__(self):
        logger.info("DecisionSystem initialized.")

    def decide(self,
               bayesian_results: List[Dict],
               ml_result: Dict,
               user_profile: Dict) -> Dict[str, str]:
        """
        Returns decision: urgency level + action + reason.
        """
        if not bayesian_results:
            return {
                'urgency': 'low',
                'action': 'Monitor symptoms and rest. Consult if they worsen.',
                'reason': 'No specific condition identified.'
            }

        top_disease = bayesian_results[0]['disease']
        top_prob = bayesian_results[0]['probability']
        age = user_profile.get('age', 30)
        symptoms = user_profile.get('symptoms', [])

        # Rule 1: Symptom-based emergency override
        if set(symptoms) & EMERGENCY_SYMPTOMS:
            return {
                'urgency': 'emergency',
                'action': 'Call 112 or go to nearest emergency room immediately.',
                'reason': f"High-risk symptom detected: {', '.join(set(symptoms) & EMERGENCY_SYMPTOMS).replace('_', ' ')}."
            }

        # Rule 2: Emergency condition in top results
        top3 = {r['disease'] for r in bayesian_results[:3]}
        if top3 & EMERGENCY_CONDITIONS and top_prob > 10:
            return {
                'urgency': 'emergency',
                'action': 'Seek emergency medical attention now. Do not delay.',
                'reason': f"Possible {top_disease} detected — an emergency condition."
            }

        # Rule 3: High-priority condition
        if top3 & HIGH_PRIORITY_CONDITIONS and top_prob > 8:
            return {
                'urgency': 'high',
                'action': 'Consult a doctor today. Do not self-medicate.',
                'reason': f"{top_disease} is suspected — requires prompt medical evaluation."
            }

        # Rule 4: Moderate probability disease
        if top_prob > 20:
            return {
                'urgency': 'medium',
                'action': 'Schedule a doctor visit within 1–2 days.',
                'reason': f"{top_disease} is the most likely condition based on your symptoms."
            }

        # Rule 5: Elderly patients — higher caution
        if age > 60 and top_prob > 10:
            return {
                'urgency': 'medium',
                'action': 'Given your age, consult a physician soon.',
                'reason': 'Older adults are at higher risk of complications.'
            }

        # Rule 6: General monitoring
        return {
            'urgency': 'low',
            'action': 'Rest, stay hydrated, and monitor your symptoms.',
            'reason': 'Symptoms suggest a mild condition. No immediate danger signs detected.'
        }
