# Explainable AI for Medical Diagnosis

🏥 **Problem**: Black-box ML models lack trust in healthcare  
✅ **Solution**: XGBoost + SHAP for transparent heart disease prediction

## Features

- **XGBoost Classifier** for accurate disease prediction
- **SHAP Explanations** showing why each prediction was made  
- **Feature Importance** rankings for medical insights
- **Synthetic Dataset** with realistic medical correlations

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run demo
python demo.py

# Run full analysis
python explainable_medical_ai.py
```

## Key Components

- `explainable_medical_ai.py` - Main XAI model with SHAP integration
- `demo.py` - Quick demonstration with high/low risk examples
- `requirements.txt` - Essential packages (XGBoost, SHAP, pandas)

## Medical Features

- **age**: Patient age
- **sex**: Gender (1=male, 0=female)  
- **cp**: Chest pain type (0-3)
- **trestbps**: Resting blood pressure
- **chol**: Cholesterol level
- **exang**: Exercise induced angina
- **oldpeak**: ST depression induced by exercise

## Why This Matters

Healthcare AI must be **explainable** to gain physician trust. This system shows:
- Which features drove each prediction
- How confident the model is
- Global patterns across all patients

Perfect for research in **interpretable ML** and **trustworthy AI** in healthcare.