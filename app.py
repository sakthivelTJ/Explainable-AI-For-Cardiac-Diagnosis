from flask import Flask, render_template, request, jsonify
import numpy as np
from explainable_medical_ai import ExplainableHeartDiseaseModel
from bp_prediction import BloodPressurePredictionModel
from sugar_prediction import BloodSugarPredictionModel

app = Flask(__name__)
model = None
bp_model = None
sugar_model = None

def init_model():
    global model, bp_model, sugar_model
    model = ExplainableHeartDiseaseModel()
    data = model.create_sample_data(1000)
    model.train(data)
    
    bp_model = BloodPressurePredictionModel()
    bp_data = bp_model.create_sample_data(1000)
    bp_model.train(bp_data)
    
    sugar_model = BloodSugarPredictionModel()
    sugar_data = sugar_model.create_sample_data(1000)
    sugar_model.train(sugar_data)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        patient_name = request.form.get('patient_name', 'Unknown Patient')
        patient_id = request.form.get('patient_id', 'N/A')
        
        patient_data = [
            float(request.form['age']),
            int(request.form['sex']),
            int(request.form['cp']),
            120.0,  # default blood pressure
            200.0,  # default cholesterol
            0,      # default fbs
            int(request.form['restecg']),
            float(request.form['thalach']),
            int(request.form['exang']),
            float(request.form['oldpeak']),
            int(request.form['slope']),
            int(request.form['ca']),
            int(request.form['thal']),
            int(request.form['family_history']),
            int(request.form['smoking']),
            int(request.form['diabetes'])
        ]
        
        # Calculate BMI
        height = float(request.form['height'])  # in cm
        weight = float(request.form['weight'])  # in kg
        bmi = weight / ((height / 100) ** 2)
        
        # Predict Blood Pressure using separate model
        bp_patient_data = [
            float(request.form['age']),
            int(request.form['sex']),
            bmi,
            int(request.form['smoking']),
            int(request.form['diabetes']),
            int(request.form['family_history']),
            float(request.form.get('exercise_hours', 3)),  # default 3 hours
            float(request.form.get('sodium_intake', 2500)),  # default 2500mg
            float(request.form.get('stress_level', 5)),  # default 5/10
            float(request.form.get('sleep_hours', 7))  # default 7 hours
        ]
        bp_prediction = bp_model.predict_bp(bp_patient_data)
        
        # Predict Blood Sugar using separate model
        sugar_patient_data = [
            float(request.form['age']),
            int(request.form['sex']),
            bmi,
            int(request.form['diabetes']),
            int(request.form['family_history']),
            float(request.form.get('exercise_hours', 3)),  # default 3 hours
            float(request.form.get('diet_quality', 6)),  # default 6/10
            float(request.form.get('stress_level', 5)),  # default 5/10
            float(request.form.get('sleep_hours', 7)),  # default 7 hours
            float(request.form.get('fasting_hours', 12))  # default 12 hours
        ]
        sugar_prediction = sugar_model.predict_sugar(sugar_patient_data)
        
        # BMI Category
        if bmi < 18.5:
            bmi_category = "Underweight"
            bmi_risk = "Moderate"
        elif bmi < 25:
            bmi_category = "Normal"
            bmi_risk = "Low"
        elif bmi < 30:
            bmi_category = "Overweight"
            bmi_risk = "Moderate"
        else:
            bmi_category = "Obese"
            bmi_risk = "High"
        
        patient_scaled = model.scaler.transform(np.array(patient_data).reshape(1, -1))
        prediction = model.model.predict(patient_scaled)[0]
        probability = model.model.predict_proba(patient_scaled)[0]
        
        shap_values = model.explainer(patient_scaled)
        feature_importance = list(zip(model.feature_names, shap_values.values[0]))
        feature_importance.sort(key=lambda x: abs(x[1]), reverse=True)
        
        disease_prob = float(probability[1])
        
        # Comprehensive assessment for all probability ranges
        if disease_prob >= 0.9:
            heart_attack_risk = "CRITICAL"
            heart_attack_possibility = "Extremely High (90-100%)"
            surgery_needed = "EMERGENCY SURGERY REQUIRED"
            surgery_type = "Immediate Life-Saving Intervention"
            severity_level = "Life-Threatening"
            prognosis = "Critical - Immediate intervention required"
            surgery_details = [
                "Emergency CABG (Coronary Artery Bypass Graft)",
                "Primary PCI with multiple stents",
                "IABP (Intra-Aortic Balloon Pump)",
                "ECMO if cardiogenic shock",
                "Emergency valve replacement if indicated"
            ]
            recommendations = [
                "Immediate cardiac ICU admission",
                "Continuous cardiac monitoring",
                "Emergency catheterization <90 minutes",
                "Cardiothoracic surgery consultation"
            ]
        elif disease_prob >= 0.8:
            heart_attack_risk = "VERY HIGH"
            heart_attack_possibility = "Very High (80-90%)"
            surgery_needed = "URGENT SURGERY REQUIRED"
            surgery_type = "Urgent Cardiac Intervention"
            severity_level = "Severe"
            prognosis = "Serious - Urgent treatment needed"
            surgery_details = [
                "Urgent CABG within 24-48 hours",
                "Multi-vessel PCI with drug-eluting stents",
                "Rotational atherectomy for calcified lesions",
                "IVUS-guided stent placement",
                "Possible valve repair/replacement"
            ]
            recommendations = [
                "Urgent cardiology consultation",
                "Pre-operative cardiac assessment",
                "Dual antiplatelet therapy",
                "High-intensity statin therapy"
            ]
        elif disease_prob >= 0.7:
            heart_attack_risk = "HIGH"
            heart_attack_possibility = "High (70-80%)"
            surgery_needed = "SURGERY RECOMMENDED"
            surgery_type = "Elective Cardiac Surgery"
            severity_level = "Moderate to Severe"
            prognosis = "Good with surgical intervention"
            surgery_details = [
                "Elective CABG (2-3 vessel disease)",
                "PCI with drug-eluting stents",
                "FFR-guided revascularization",
                "Hybrid coronary revascularization",
                "Minimally invasive cardiac surgery"
            ]
            recommendations = [
                "Cardiology consultation within 1 week",
                "Stress testing and imaging",
                "Cardiac rehabilitation program",
                "Lifestyle modification counseling"
            ]
        elif disease_prob >= 0.6:
            heart_attack_risk = "MODERATE-HIGH"
            heart_attack_possibility = "Moderate-High (60-70%)"
            surgery_needed = "SURGERY LIKELY NEEDED"
            surgery_type = "Planned Cardiac Intervention"
            severity_level = "Moderate"
            prognosis = "Good with treatment"
            surgery_details = [
                "Single or multi-vessel PCI",
                "Drug-eluting balloon angioplasty",
                "Coronary atherectomy",
                "CABG if anatomy suitable",
                "Percutaneous valve intervention"
            ]
            recommendations = [
                "Cardiology follow-up in 2 weeks",
                "Comprehensive cardiac evaluation",
                "Medical optimization",
                "Risk factor modification"
            ]
        elif disease_prob >= 0.5:
            heart_attack_risk = "MODERATE"
            heart_attack_possibility = "Moderate (50-60%)"
            surgery_needed = "MONITORING WITH POSSIBLE INTERVENTION"
            surgery_type = "Conservative vs Interventional"
            severity_level = "Mild to Moderate"
            prognosis = "Good with proper management"
            surgery_details = [
                "Diagnostic cardiac catheterization",
                "Selective PCI if indicated",
                "Medical therapy optimization",
                "Coronary CT angiography",
                "Stress testing evaluation"
            ]
            recommendations = [
                "Cardiology consultation in 1 month",
                "Regular monitoring",
                "Lifestyle modifications",
                "Medication compliance"
            ]
        elif disease_prob >= 0.4:
            heart_attack_risk = "LOW-MODERATE"
            heart_attack_possibility = "Low-Moderate (40-50%)"
            surgery_needed = "MEDICAL MANAGEMENT"
            surgery_type = "Non-invasive Treatment"
            severity_level = "Mild"
            prognosis = "Very good with lifestyle changes"
            surgery_details = [
                "Medical therapy optimization",
                "Lifestyle intervention program",
                "Regular cardiac monitoring",
                "Preventive medications",
                "Risk factor control"
            ]
            recommendations = [
                "Primary care follow-up",
                "Annual cardiac screening",
                "Diet and exercise program",
                "Blood pressure control"
            ]
        elif disease_prob >= 0.3:
            heart_attack_risk = "LOW"
            heart_attack_possibility = "Low (30-40%)"
            surgery_needed = "NO SURGERY NEEDED"
            surgery_type = "Preventive Care"
            severity_level = "Minimal"
            prognosis = "Excellent with prevention"
            surgery_details = [
                "Preventive cardiac screening",
                "Lifestyle counseling",
                "Risk factor assessment",
                "Regular health monitoring",
                "Preventive medications if needed"
            ]
            recommendations = [
                "Annual health check-ups",
                "Maintain healthy lifestyle",
                "Regular exercise program",
                "Cholesterol monitoring"
            ]
        else:
            heart_attack_risk = "VERY LOW"
            heart_attack_possibility = "Very Low (<30%)"
            surgery_needed = "NO SURGERY NEEDED"
            surgery_type = "Preventive Care Only"
            severity_level = "Minimal"
            prognosis = "Excellent"
            surgery_details = [
                "Routine health maintenance",
                "Preventive screening",
                "Healthy lifestyle promotion",
                "Regular wellness checks",
                "Cardiovascular risk prevention"
            ]
            recommendations = [
                "Continue healthy habits",
                "Regular exercise",
                "Balanced diet",
                "Stress management"
            ]
        
        # Dietary recommendations based on risk level
        if disease_prob >= 0.8:
            dietary_recommendations = [
                "Strict cardiac diet: <1500mg sodium daily",
                "Mediterranean diet with omega-3 rich foods",
                "Limit saturated fats to <7% of calories",
                "Increase fiber intake to 25-30g daily",
                "Avoid processed and fried foods completely"
            ]
            activity_recommendations = [
                "Bed rest with gradual mobilization",
                "Supervised cardiac rehabilitation",
                "No strenuous activities until cleared",
                "Monitor heart rate during any activity"
            ]
            lifestyle_controls = [
                "Complete smoking cessation immediately",
                "Strict medication compliance",
                "Daily weight monitoring",
                "Stress management and counseling"
            ]
        elif disease_prob >= 0.6:
            dietary_recommendations = [
                "Heart-healthy diet: <2000mg sodium daily",
                "Lean proteins and whole grains",
                "5-7 servings fruits/vegetables daily",
                "Limit alcohol to 1 drink/day"
            ]
            activity_recommendations = [
                "Moderate exercise 30min, 5 days/week",
                "Walking, swimming, or cycling",
                "Avoid heavy lifting >20lbs"
            ]
            lifestyle_controls = [
                "Quit smoking if applicable",
                "Regular blood pressure monitoring",
                "Maintain healthy weight"
            ]
        else:
            dietary_recommendations = [
                "Balanced diet with variety",
                "Limit sodium to <2300mg daily",
                "Include heart-healthy fats"
            ]
            activity_recommendations = [
                "Regular exercise 150min/week",
                "Mix of cardio and strength training"
            ]
            lifestyle_controls = [
                "Maintain healthy lifestyle",
                "Regular health check-ups"
            ]
        
        return jsonify({
            'success': True,
            'patient_name': patient_name,
            'patient_id': patient_id,
            'prediction': 'Heart Disease' if prediction == 1 else 'No Heart Disease',
            'probability': {
                'disease': disease_prob,
                'no_disease': float(probability[0])
            },
            'heart_attack_risk': heart_attack_risk,
            'heart_attack_possibility': heart_attack_possibility,
            'surgery_needed': surgery_needed,
            'surgery_type': surgery_type,
            'severity_level': severity_level,
            'prognosis': prognosis,
            'surgery_details': surgery_details,
            'recommendations': recommendations,
            'dietary_recommendations': dietary_recommendations,
            'activity_recommendations': activity_recommendations,
            'lifestyle_controls': lifestyle_controls,
            'feature_importance': [(name, float(importance)) for name, importance in feature_importance[:10]],
            'bmi': round(bmi, 1),
            'bmi_category': bmi_category,
            'bmi_risk': bmi_risk,
            'bp_prediction': bp_prediction,
            'sugar_prediction': sugar_prediction,
            'height': height,
            'weight': weight
        })
    
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

if __name__ == '__main__':
    init_model()
    app.run(debug=True)