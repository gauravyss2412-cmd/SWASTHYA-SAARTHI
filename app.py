"""
Swasthya Saathi (स्वास्थ्य सारथी) - AI-Powered Health Symptom Checker
Flask Backend Application
"""

import json
import os
import logging
from flask import Flask, request, jsonify, render_template, session
from flask_cors import CORS
from datetime import datetime
import uuid

from engine.nlp_processor import NLPProcessor
from engine.symptom_reasoner import SymptomReasoner
from engine.bayesian_engine import BayesianEngine
from engine.decision_system import DecisionSystem
from engine.ml_classifier import MLClassifier

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Load config
config_path = os.path.join(os.path.dirname(__file__), 'config.json')
with open(config_path, 'r') as f:
    config = json.load(f)

app = Flask(__name__)
app.secret_key = config.get('secret_key', 'swasthya-saathi-secret-2024')
CORS(app)

# Initialize AI engines
nlp = NLPProcessor()
reasoner = SymptomReasoner()
bayesian = BayesianEngine()
decision = DecisionSystem()
classifier = MLClassifier()

logger.info("All AI engines initialized successfully.")


@app.route('/')
def index():
    """Serve the main UI."""
    return render_template('index.html')


@app.route('/api/analyze', methods=['POST'])
def analyze_symptoms():
    """
    Main endpoint: accepts symptom text, returns diagnosis with
    possible conditions, urgency, and recommendations.
    """
    try:
        data = request.get_json()
        if not data or 'symptoms' not in data:
            return jsonify({'error': 'No symptoms provided'}), 400

        symptoms_text = data.get('symptoms', '').strip()
        user_profile = data.get('profile', {})
        session_id = data.get('session_id', str(uuid.uuid4()))

        if not symptoms_text:
            return jsonify({'error': 'Symptoms text is empty'}), 400

        logger.info(f"[{session_id}] Analyzing: {symptoms_text[:80]}...")

        # Step 1: NLP — extract symptom entities
        extracted = nlp.extract_symptoms(symptoms_text)
        detected_symptoms = extracted['symptoms']
        language = extracted.get('language', 'en')

        if not detected_symptoms:
            return jsonify({
                'session_id': session_id,
                'status': 'no_symptoms_detected',
                'message': 'Could not detect specific symptoms. Please describe what you feel in more detail.',
                'suggestions': [
                    'Describe pain location (e.g., "headache", "chest pain")',
                    'Mention duration (e.g., "fever since 2 days")',
                    'Describe severity (e.g., "mild", "severe")',
                ]
            }), 200

        # Step 2: FOPL Reasoning — rule-based disease filtering
        rule_matches = reasoner.infer_diseases(detected_symptoms)

        # Step 3: Bayesian — probabilistic ranking
        bayesian_results = bayesian.calculate_probabilities(
            detected_symptoms, user_profile
        )

        # Step 4: ML Classifier — category prediction
        ml_result = classifier.classify(detected_symptoms, user_profile)

        # Step 5: Decision System — urgency and action
        decision_result = decision.decide(
            bayesian_results, ml_result, user_profile
        )

        # Merge all results
        response = _build_response(
            session_id=session_id,
            symptoms_text=symptoms_text,
            detected_symptoms=detected_symptoms,
            rule_matches=rule_matches,
            bayesian_results=bayesian_results,
            ml_result=ml_result,
            decision_result=decision_result,
            language=language,
            user_profile=user_profile
        )

        logger.info(f"[{session_id}] Analysis complete. Urgency: {decision_result['urgency']}")
        return jsonify(response), 200

    except Exception as e:
        logger.error(f"Error in /api/analyze: {e}", exc_info=True)
        return jsonify({'error': 'Internal server error. Please try again.'}), 500


@app.route('/api/followup', methods=['POST'])
def followup_question():
    """Generate adaptive follow-up questions based on current symptoms."""
    try:
        data = request.get_json()
        symptoms = data.get('symptoms', [])
        answers = data.get('answers', {})

        questions = nlp.generate_followup_questions(symptoms, answers)
        return jsonify({'questions': questions}), 200

    except Exception as e:
        logger.error(f"Error in /api/followup: {e}", exc_info=True)
        return jsonify({'error': 'Could not generate follow-up questions'}), 500


@app.route('/api/feedback', methods=['POST'])
def submit_feedback():
    """Accept user feedback for reinforcement learning loop."""
    try:
        data = request.get_json()
        session_id = data.get('session_id')
        helpful = data.get('helpful', None)
        actual_condition = data.get('actual_condition', '')

        # Log feedback (in production, store in DB for RL training)
        logger.info(
            f"Feedback [{session_id}]: helpful={helpful}, "
            f"actual_condition={actual_condition}"
        )

        return jsonify({'status': 'Thank you for your feedback!'}), 200

    except Exception as e:
        logger.error(f"Error in /api/feedback: {e}", exc_info=True)
        return jsonify({'error': 'Could not record feedback'}), 500


@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint."""
    return jsonify({
        'status': 'healthy',
        'app': 'Swasthya Saathi',
        'version': config.get('version', '1.0.0'),
        'timestamp': datetime.utcnow().isoformat()
    }), 200


@app.route('/api/symptoms/list', methods=['GET'])
def get_symptom_list():
    """Return known symptoms for autocomplete."""
    return jsonify({
        'symptoms': nlp.get_known_symptoms()
    }), 200


def _build_response(session_id, symptoms_text, detected_symptoms,
                    rule_matches, bayesian_results, ml_result,
                    decision_result, language, user_profile):
    """Assemble final response object."""
    top_conditions = bayesian_results[:5] if bayesian_results else []

    # Merge rule matches into bayesian results for display
    for cond in top_conditions:
        cond['rule_confirmed'] = cond['disease'] in rule_matches

    precautions = _get_precautions(top_conditions, decision_result['urgency'])
    follow_up_questions = nlp.generate_followup_questions(detected_symptoms, {})

    return {
        'session_id': session_id,
        'timestamp': datetime.utcnow().isoformat(),
        'input': {
            'text': symptoms_text,
            'language': language,
        },
        'detected_symptoms': detected_symptoms,
        'conditions': top_conditions,
        'illness_category': ml_result,
        'urgency': decision_result['urgency'],
        'urgency_reason': decision_result['reason'],
        'action': decision_result['action'],
        'precautions': precautions,
        'follow_up_questions': follow_up_questions[:3],
        'disclaimer': config.get('disclaimer', ''),
        'advice': _get_advice(decision_result['urgency']),
    }


def _get_precautions(conditions, urgency):
    """Get precautions based on top conditions and urgency."""
    precaution_map = {
        'Influenza': ['Rest adequately', 'Stay hydrated', 'Avoid contact with others', 'Monitor temperature'],
        'Common Cold': ['Warm fluids', 'Rest', 'Steam inhalation', 'Vitamin C intake'],
        'COVID-19': ['Isolate immediately', 'Wear mask', 'Monitor oxygen levels', 'Contact health authorities'],
        'Dengue': ['Rest', 'Platelet monitoring', 'Stay hydrated', 'Avoid NSAIDs'],
        'Typhoid': ['Strict bed rest', 'Soft diet', 'Maintain hydration', 'Avoid raw food'],
        'Malaria': ['Medical consultation urgent', 'Blood test required', 'Avoid mosquito exposure'],
        'Pneumonia': ['Seek immediate care', 'Monitor breathing', 'Stay warm'],
        'Gastroenteritis': ['ORS solution', 'Light diet (BRAT)', 'Hygiene', 'Avoid dairy'],
        'Hypertension': ['Reduce salt intake', 'Avoid stress', 'Monitor BP regularly'],
        'Migraine': ['Dark quiet room', 'Cold compress', 'Avoid triggers', 'Hydrate'],
    }

    all_precautions = set()
    for cond in conditions[:3]:
        disease = cond.get('disease', '')
        if disease in precaution_map:
            all_precautions.update(precaution_map[disease])

    if urgency == 'emergency':
        all_precautions.add('Call emergency services immediately')
        all_precautions.add('Do not drive yourself to hospital')

    return list(all_precautions)[:6]


def _get_advice(urgency):
    advice_map = {
        'low': 'Monitor your symptoms over the next 24–48 hours. Rest well and stay hydrated.',
        'medium': 'Consider visiting a general physician within the next 1–2 days. Avoid self-medicating.',
        'high': 'Please consult a doctor today. Your symptoms require professional evaluation.',
        'emergency': '🚨 Seek emergency medical care immediately. Call 112 or go to the nearest ER.',
    }
    return advice_map.get(urgency, advice_map['medium'])


if __name__ == '__main__':
    port = config.get('port', 5000)
    debug = config.get('debug', False)
    logger.info(f"Starting Swasthya Saathi on port {port}")
    app.run(host='0.0.0.0', port=port, debug=debug)
