import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

class BloodPressurePredictionModel:
    def __init__(self):
        self.model = None
        self.scaler = StandardScaler()
        self.feature_names = [
            'age', 'sex', 'bmi', 'smoking', 'diabetes', 'family_history',
            'exercise_hours', 'sodium_intake', 'stress_level', 'sleep_hours'
        ]
    
    def create_sample_data(self, n_samples=1000):
        """Generate synthetic blood pressure dataset"""
        np.random.seed(42)
        
        data = []
        for i in range(n_samples):
            age = np.random.uniform(20, 80)
            sex = np.random.choice([0, 1])  # 0=female, 1=male
            height = np.random.uniform(150, 190)  # cm
            weight = np.random.uniform(50, 120)   # kg
            bmi = weight / ((height / 100) ** 2)
            smoking = np.random.choice([0, 1], p=[0.7, 0.3])
            diabetes = np.random.choice([0, 1], p=[0.8, 0.2])
            family_history = np.random.choice([0, 1], p=[0.6, 0.4])
            exercise_hours = np.random.uniform(0, 10)
            sodium_intake = np.random.uniform(1000, 4000)  # mg/day
            stress_level = np.random.uniform(1, 10)
            sleep_hours = np.random.uniform(4, 10)
            
            # Calculate systolic BP based on risk factors
            systolic_bp = 90  # baseline
            systolic_bp += (age - 20) * 0.8  # age effect
            systolic_bp += sex * 8  # male effect
            systolic_bp += max(0, (bmi - 25) * 2)  # BMI effect
            systolic_bp += smoking * 15  # smoking effect
            systolic_bp += diabetes * 20  # diabetes effect
            systolic_bp += family_history * 12  # family history
            systolic_bp -= exercise_hours * 2  # exercise benefit
            systolic_bp += (sodium_intake - 2000) / 100  # sodium effect
            systolic_bp += stress_level * 3  # stress effect
            systolic_bp -= (sleep_hours - 6) * 2  # sleep effect
            
            # Add some randomness
            systolic_bp += np.random.normal(0, 10)
            systolic_bp = max(80, min(200, systolic_bp))  # realistic range
            
            data.append([
                age, sex, bmi, smoking, diabetes, family_history,
                exercise_hours, sodium_intake, stress_level, sleep_hours,
                systolic_bp
            ])
        
        columns = self.feature_names + ['systolic_bp']
        return pd.DataFrame(data, columns=columns)
    
    def train(self, data):
        """Train the blood pressure prediction model"""
        X = data[self.feature_names]
        y = data['systolic_bp']
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        self.model = RandomForestRegressor(n_estimators=100, random_state=42)
        self.model.fit(X_train_scaled, y_train)
        
        y_pred = self.model.predict(X_test_scaled)
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        print(f"BP Model - MAE: {mae:.2f}, R²: {r2:.3f}")
        return X_test_scaled, y_test
    
    def predict_bp(self, patient_data):
        """Predict blood pressure for a patient"""
        patient_scaled = self.scaler.transform(np.array(patient_data).reshape(1, -1))
        predicted_bp = self.model.predict(patient_scaled)[0]
        
        # Categorize BP
        if predicted_bp < 120:
            category = "Normal"
            risk = "Low"
            recommendation = "Maintain healthy lifestyle"
        elif predicted_bp < 130:
            category = "Elevated"
            risk = "Moderate"
            recommendation = "Lifestyle modifications recommended"
        elif predicted_bp < 140:
            category = "Stage 1 Hypertension"
            risk = "High"
            recommendation = "Medical consultation required"
        else:
            category = "Stage 2 Hypertension"
            risk = "Very High"
            recommendation = "Immediate medical attention needed"
        
        return {
            'predicted_bp': round(predicted_bp, 1),
            'category': category,
            'risk': risk,
            'recommendation': recommendation
        }

def main():
    model = BloodPressurePredictionModel()
    data = model.create_sample_data(1000)
    model.train(data)
    
    # Test prediction
    test_patient = [45, 1, 28.5, 1, 0, 1, 2, 3000, 7, 6]  # age, sex, bmi, smoking, diabetes, family_history, exercise, sodium, stress, sleep
    result = model.predict_bp(test_patient)
    print(f"Predicted BP: {result}")

if __name__ == "__main__":
    main()