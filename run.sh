#!/bin/bash
# ─────────────────────────────────────────────────────────────────
# Swasthya Saathi — Quick Start Script
# ─────────────────────────────────────────────────────────────────

set -e

echo ""
echo "  ⚕️  Swasthya Saathi — स्वास्थ्य सारथी"
echo "  AI-Powered Health Symptom Checker"
echo "─────────────────────────────────────────────────────────────"

# Check Python
if ! command -v python3 &>/dev/null && ! command -v python &>/dev/null; then
    echo "❌ Python not found. Please install Python 3.9+"
    exit 1
fi

PYTHON=$(command -v python3 || command -v python)
echo "✔ Python: $($PYTHON --version)"

# Check / create virtual environment
if [ ! -d "venv" ]; then
    echo "📦 Creating virtual environment..."
    $PYTHON -m venv venv
fi

# Activate
source venv/bin/activate 2>/dev/null || source venv/Scripts/activate 2>/dev/null || true

# Install dependencies
echo "📦 Installing dependencies..."
pip install -r requirements.txt -q

echo ""
echo "✅ All dependencies installed."
echo "🚀 Starting server on http://localhost:5000"
echo ""
echo "  Press Ctrl+C to stop."
echo "─────────────────────────────────────────────────────────────"

python app.py
