"""
test_basic.py — Unit tests for Swasthya Saathi core engines.
Run with: python -m pytest test_basic.py -v
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest
from engine.nlp_processor import NLPProcessor
from engine.symptom_reasoner import SymptomReasoner
from engine.bayesian_engine import BayesianEngine
from engine.decision_system import DecisionSystem
from engine.ml_classifier import MLClassifier


# ─── NLP Tests ────────────────────────────────────────────────────────────────

class TestNLPProcessor:
    def setup_method(self):
        self.nlp = NLPProcessor()

    def test_basic_symptom_extraction(self):
        result = self.nlp.extract_symptoms("I have fever and body ache")
        assert 'fever' in result['symptoms']
        assert 'body_ache' in result['symptoms']

    def test_hindi_symptom_extraction(self):
        result = self.nlp.extract_symptoms("mujhe bukhar hai aur badan dard hai")
        assert 'fever' in result['symptoms']

    def test_language_detection_english(self):
        result = self.nlp.extract_symptoms("I have a headache")
        assert result['language'] == 'en'

    def test_empty_input(self):
        result = self.nlp.extract_symptoms("  ")
        assert result['symptoms'] == []

    def test_multiple_symptoms(self):
        text = "fever, cough, runny nose, sore throat and weakness"
        result = self.nlp.extract_symptoms(text)
        assert len(result['symptoms']) >= 3

    def test_followup_questions_generated(self):
        questions = self.nlp.generate_followup_questions(['fever', 'cough'], {})
        assert len(questions) >= 1
        assert isinstance(questions[0], str)

    def test_known_symptoms_list(self):
        symptoms = self.nlp.get_known_symptoms()
        assert len(symptoms) > 10
        assert isinstance(symptoms[0], str)

    def test_trigram_matching(self):
        result = self.nlp.extract_symptoms("shortness of breath")
        assert 'shortness_of_breath' in result['symptoms']


# ─── Symptom Reasoner Tests ────────────────────────────────────────────────────

class TestSymptomReasoner:
    def setup_method(self):
        self.reasoner = SymptomReasoner()

    def test_influenza_rule_fires(self):
        symptoms = ['fever', 'body_ache', 'chills', 'cough', 'weakness']
        diseases = self.reasoner.infer_diseases(symptoms)
        assert 'Influenza' in diseases

    def test_common_cold_rule(self):
        symptoms = ['runny_nose', 'sore_throat', 'cough']
        diseases = self.reasoner.infer_diseases(symptoms)
        assert 'Common Cold' in diseases

    def test_empty_symptoms_no_match(self):
        diseases = self.reasoner.infer_diseases([])
        assert len(diseases) == 0

    def test_gastroenteritis_rule(self):
        symptoms = ['nausea', 'diarrhea', 'vomiting', 'abdominal_pain']
        diseases = self.reasoner.infer_diseases(symptoms)
        assert 'Gastroenteritis' in diseases

    def test_insufficient_symptoms_no_match(self):
        # Only required, no optional — won't fire for Influenza (needs 2 optional)
        symptoms = ['fever', 'body_ache']  # 0 optional for flu
        diseases = self.reasoner.infer_diseases(symptoms)
        assert 'Influenza' not in diseases

    def test_missing_symptoms_returned(self):
        missing = self.reasoner.get_missing_symptoms('Influenza', ['fever'])
        assert isinstance(missing, list)
        assert len(missing) > 0


# ─── Bayesian Engine Tests ─────────────────────────────────────────────────────

class TestBayesianEngine:
    def setup_method(self):
        self.engine = BayesianEngine()

    def test_returns_ranked_list(self):
        results = self.engine.calculate_probabilities(['fever', 'cough'], {})
        assert isinstance(results, list)
        assert len(results) > 0

    def test_probabilities_sum_approx_100(self):
        results = self.engine.calculate_probabilities(['fever', 'cough', 'body_ache'], {})
        total = sum(r['probability'] for r in results)
        assert 95 <= total <= 105  # allow rounding errors

    def test_top_disease_has_highest_probability(self):
        results = self.engine.calculate_probabilities(
            ['fever', 'body_ache', 'chills', 'weakness', 'cough'], {}
        )
        probs = [r['probability'] for r in results]
        assert probs == sorted(probs, reverse=True)

    def test_dengue_symptoms_rank_dengue_high(self):
        results = self.engine.calculate_probabilities(
            ['fever', 'body_ache', 'rash', 'eye_pain', 'headache'], {}
        )
        top3 = [r['disease'] for r in results[:3]]
        assert 'Dengue' in top3

    def test_confidence_band_present(self):
        results = self.engine.calculate_probabilities(['fever'], {})
        for r in results:
            assert 'confidence_band' in r
            assert r['confidence_band'] in ('High', 'Moderate', 'Low', 'Very Low')

    def test_empty_symptoms_returns_empty(self):
        results = self.engine.calculate_probabilities([], {})
        assert results == []


# ─── Decision System Tests ─────────────────────────────────────────────────────

class TestDecisionSystem:
    def setup_method(self):
        self.decision = DecisionSystem()

    def _make_results(self, disease, prob):
        return [{'disease': disease, 'probability': prob}]

    def test_emergency_condition(self):
        results = self._make_results('Heart Attack', 35.0)
        result = self.decision.decide(results, {}, {'age': 55})
        assert result['urgency'] == 'emergency'

    def test_emergency_symptom_override(self):
        results = self._make_results('Common Cold', 50.0)
        result = self.decision.decide(results, {}, {'symptoms': ['chest_pain']})
        assert result['urgency'] == 'emergency'

    def test_low_risk_common_cold(self):
        results = self._make_results('Common Cold', 15.0)
        result = self.decision.decide(results, {}, {'age': 25})
        assert result['urgency'] in ('low', 'medium')

    def test_empty_results_gives_low_urgency(self):
        result = self.decision.decide([], {}, {})
        assert result['urgency'] == 'low'

    def test_high_priority_disease(self):
        results = self._make_results('Dengue', 25.0)
        result = self.decision.decide(results, {}, {'age': 30})
        assert result['urgency'] in ('high', 'emergency')

    def test_elderly_age_modifier(self):
        results = self._make_results('Influenza', 12.0)
        result = self.decision.decide(results, {}, {'age': 70})
        assert result['urgency'] in ('medium', 'high')


# ─── ML Classifier Tests ───────────────────────────────────────────────────────

class TestMLClassifier:
    def setup_method(self):
        self.clf = MLClassifier()

    def test_gi_symptoms_classified_correctly(self):
        result = self.clf.classify(['nausea', 'vomiting', 'diarrhea', 'abdominal_pain'], {})
        assert result['category'] == 'Gastrointestinal'

    def test_respiratory_symptoms(self):
        result = self.clf.classify(['shortness_of_breath', 'wheezing', 'cough'], {})
        assert result['category'] == 'Respiratory'

    def test_returns_icon(self):
        result = self.clf.classify(['fever', 'cough'], {})
        assert 'icon' in result
        assert result['icon'] != ''

    def test_empty_symptoms_returns_unknown(self):
        result = self.clf.classify([], {})
        assert result['category'] == 'Unknown'

    def test_cardiovascular_detection(self):
        result = self.clf.classify(['chest_pain', 'palpitations', 'shortness_of_breath'], {})
        assert result['category'] == 'Cardiovascular'

    def test_score_between_0_and_100(self):
        result = self.clf.classify(['fever', 'cough', 'body_ache'], {})
        assert 0 <= result['score'] <= 100


# ─── Integration Test ─────────────────────────────────────────────────────────

class TestIntegration:
    def setup_method(self):
        self.nlp = NLPProcessor()
        self.reasoner = SymptomReasoner()
        self.bayesian = BayesianEngine()
        self.decision = DecisionSystem()
        self.clf = MLClassifier()

    def test_full_pipeline_flu(self):
        """End-to-end: flu symptoms should result in Influenza being ranked."""
        text = "I have high fever with chills, severe body ache, headache and cough since 2 days"
        extracted = self.nlp.extract_symptoms(text)
        symptoms = extracted['symptoms']
        assert len(symptoms) > 0

        rule_matches = self.reasoner.infer_diseases(symptoms)
        bayesian = self.bayesian.calculate_probabilities(symptoms, {'age': 30})
        ml = self.clf.classify(symptoms, {})
        decision = self.decision.decide(bayesian, ml, {'age': 30})

        assert len(bayesian) > 0
        assert ml['category'] != 'Unknown'
        assert decision['urgency'] in ('low', 'medium', 'high', 'emergency')

    def test_full_pipeline_emergency(self):
        """Chest pain + shortness of breath → emergency."""
        text = "severe chest pain, shortness of breath, feeling dizzy, palpitations"
        extracted = self.nlp.extract_symptoms(text)
        symptoms = extracted['symptoms']

        bayesian = self.bayesian.calculate_probabilities(symptoms, {'age': 55})
        ml = self.clf.classify(symptoms, {})
        decision = self.decision.decide(bayesian, ml, {'age': 55, 'symptoms': symptoms})

        assert decision['urgency'] == 'emergency'


if __name__ == '__main__':
    pytest.main([__file__, '-v', '--tb=short'])
