# Swasthya Saathi — स्वास्थ्य सारथी
### AI-Powered Health Symptom Checker

> **Disclaimer:** This tool is for educational purposes only and is NOT a substitute for professional medical advice. Always consult a qualified doctor.

---

## Overview

**Swasthya Saathi** (Health Companion) is a multi-layer AI health assistant that accepts natural language symptom descriptions (English or Hindi) and returns a probabilistic analysis of possible conditions, illness category, urgency level, and actionable recommendations.

Built with a 5-stage AI pipeline:

```
User Input → NLP Extraction → FOPL Reasoning → Bayesian Ranking → ML Classification → Decision System
```

---

## Features

- **Natural Language Input** — Describe symptoms in plain English or Hindi
- **NLP Symptom Extraction** — Tokenization, bigram/trigram matching, bilingual lexicon
- **FOPL Rule Engine** — First Order Predicate Logic rules (24+ diseases)
- **Bayesian Inference** — Probabilistic disease ranking with P(Disease | Symptoms)
- **ML Classifier** — Illness category detection (Viral, Bacterial, Cardiovascular, etc.)
- **Decision System** — Urgency scoring with safety-first logic
- **Adaptive Follow-up** — Context-aware follow-up questions
- **Emergency Detection** — Immediate escalation for critical symptoms
- **User Feedback Loop** — Reinforcement learning signal collection

---

## Quick Start

### 1. Clone / Download
```bash
git clone https://github.com/yourname/swasthya-saathi.git
cd swasthya-saathi
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run
```bash
bash run.sh
# OR directly:
python app.py
```

### 4. Open in browser
```
http://localhost:5000
```

---

## Project Structure

```
swasthya_saathi/
├── app.py                    # Flask backend (main entry point)
├── config.json               # App configuration
├── requirements.txt          # Python dependencies
├── run.sh                    # Quick start script
├── test_basic.py             # Unit + integration tests
├── .gitignore
│
├── engine/
│   ├── __init__.py
│   ├── nlp_processor.py      # NLP: symptom extraction, language detection
│   ├── symptom_reasoner.py   # FOPL: rule-based inference engine
│   ├── bayesian_engine.py    # Bayesian: probabilistic disease ranking
│   ├── ml_classifier.py      # ML: illness category classifier
│   └── decision_system.py   # Decision theory: urgency + action
│
└── templates/
    └── index.html            # Full-stack UI (HTML/CSS/JS)
```

---

## API Reference

### `POST /api/analyze`
Analyze symptoms and return diagnosis.

**Request:**
```json
{
  "symptoms": "I have fever, body ache and cough since 2 days",
  "profile": { "age": 28, "gender": "male", "duration": "2-3days" },
  "session_id": "optional-uuid"
}
```

**Response:**
```json
{
  "session_id": "...",
  "detected_symptoms": ["fever", "body_ache", "cough"],
  "conditions": [
    { "disease": "Influenza", "probability": 34.2, "confidence_band": "High", "rule_confirmed": true }
  ],
  "illness_category": { "category": "Viral Infection", "icon": "🦠", "score": 78.4 },
  "urgency": "medium",
  "action": "Schedule a doctor visit within 1–2 days.",
  "precautions": ["Rest adequately", "Stay hydrated", "Monitor temperature"],
  "follow_up_questions": ["How long have you had the fever?"]
}
```

### `POST /api/feedback`
Submit user feedback for RL loop.
```json
{ "session_id": "...", "helpful": true }
```

### `GET /api/health`
Health check endpoint.

### `GET /api/symptoms/list`
Returns known symptom list for autocomplete.

---

## Running Tests

```bash
python -m pytest test_basic.py -v
```

Expected: **30+ tests passing** across NLP, Reasoner, Bayesian, Decision, Classifier, and Integration modules.

---

## AI Concepts Implemented

| Concept | Implementation |
|---|---|
| Intelligent Agent | Flask app as rational agent with goal-directed behavior |
| FOPL | `symptom_reasoner.py` — forward-chaining rule engine |
| Bayesian Inference | `bayesian_engine.py` — P(Disease\|Symptoms) via Naive Bayes |
| ML Classification | `ml_classifier.py` — dot-product similarity classifier |
| Decision Theory | `decision_system.py` — expected utility minimization |
| NLP | `nlp_processor.py` — tokenization, NER, bilingual lexicon |
| Reinforcement Learning | Feedback endpoint for RL signal collection |

---

## Deployment (Production)

```bash
gunicorn -w 4 -b 0.0.0.0:5000 app:app
```

Change `secret_key` in `config.json` before deploying.

---

## License

MIT License. See LICENSE file.

---

*Built for educational purposes. Always consult a qualified medical professional.*
