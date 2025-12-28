#!/bin/bash

# Quick start script for Spam Email Detector Web App

echo "🚀 Starting Spam Email Detector Web Application..."
echo ""

# Check if model files exist
if [ ! -f "NaiveBayes.pkl" ] || [ ! -f "CountVectorizer.pkl" ]; then
    echo "⚠️  Model files not found!"
    echo "📊 Training model first..."
    echo ""
    python3 main.py
    echo ""
    echo "✅ Model training complete!"
    echo ""
fi

echo "🌐 Starting web application..."
echo "📱 The app will open in your browser at http://localhost:8501"
echo ""

streamlit run app.py

