import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

class BloodSugarPredictionModel:
    def __init__(self):
        self.model = None
        self.scaler = StandardScaler()
        self.feature_names = [
            'age', 'sex', 'bmi', 'diabetes', 'family_history_diabetes',
            'physical_activity', 'diet_quality', 'stress_level', 'sleep_hours',
            'fasting_hours'
        ]
    
    def create_sample_data(self, n_samples=1000):
        """Generate synthetic blood sugar dataset"""
        np.random.seed(42)
        
        data = []
        for i in range(n_samples):
            age = np.random.uniform(20, 80)
            sex = np.random.choice([0, 1])  # 0=female, 1=male
            height = np.random.uniform(150, 190)  # cm
            weight = np.random.uniform(50, 120)   # kg
            bmi = weight / ((height / 100) ** 2)
            diabetes = np.random.choice([0, 1], p=[0.85, 0.15])
            family_history_diabetes = np.random.choice([0, 1], p=[0.7, 0.3])
            physical_activity = np.random.uniform(0, 10)  # hours per week
            diet_quality = np.random.uniform(1, 10)  # 1=poor, 10=excellent
            stress_level = np.random.uniform(1, 10)
            sleep_hours = np.random.uniform(4, 10)
            fasting_hours = np.random.uniform(8, 16)
            
            # Calculate blood sugar based on risk factors
            blood_sugar = 85  # baseline fasting glucose
            blood_sugar += (age - 20) * 0.3  # age effect
            blood_sugar += sex * 3  # male slightly higher
            blood_sugar += max(0, (bmi - 25) * 1.5)  # BMI effect
            blood_sugar += diabetes * 60  # diabetes major effect
            blood_sugar += family_history_diabetes * 15  # family history
            blood_sugar -= physical_activity * 2  # exercise benefit
            blood_sugar -= (diet_quality - 5) * 3  # diet quality
            blood_sugar += stress_level * 2  # stress effect
            blood_sugar -= (sleep_hours - 6) * 1.5  # sleep effect
            blood_sugar -= (fasting_hours - 8) * 1  # fasting effect
            
            # Add some randomness
            blood_sugar += np.random.normal(0, 8)
            blood_sugar = max(60, min(300, blood_sugar))  # realistic range
            
            data.append([
                age, sex, bmi, diabetes, family_history_diabetes,
                physical_activity, diet_quality, stress_level, sleep_hours,
                fasting_hours, blood_sugar
            ])
        
        columns = self.feature_names + ['blood_sugar']
        return pd.DataFrame(data, columns=columns)
    
    def train(self, data):
        """Train the blood sugar prediction model"""
        X = data[self.feature_names]
        y = data['blood_sugar']
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        self.model = RandomForestRegressor(n_estimators=100, random_state=42)
        self.model.fit(X_train_scaled, y_train)
        
        y_pred = self.model.predict(X_test_scaled)
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        print(f"Sugar Model - MAE: {mae:.2f}, R²: {r2:.3f}")
        return X_test_scaled, y_test
    
    def predict_sugar(self, patient_data):
        """Predict blood sugar for a patient"""
        patient_scaled = self.scaler.transform(np.array(patient_data).reshape(1, -1))
        predicted_sugar = self.model.predict(patient_scaled)[0]
        
        # Categorize blood sugar (fasting glucose)
        if predicted_sugar < 100:
            category = "Normal"
            risk = "Low"
            recommendation = "Maintain healthy lifestyle"
        elif predicted_sugar < 126:
            category = "Prediabetes"
            risk = "Moderate"
            recommendation = "Lifestyle changes and monitoring needed"
        else:
            category = "Diabetes"
            risk = "High"
            recommendation = "Medical management required"
        
        # HbA1c estimation (rough approximation)
        estimated_hba1c = (predicted_sugar + 46.7) / 28.7
        
        return {
            'predicted_sugar': round(predicted_sugar, 1),
            'category': category,
            'risk': risk,
            'recommendation': recommendation,
            'estimated_hba1c': round(estimated_hba1c, 1)
        }

def main():
    model = BloodSugarPredictionModel()
    data = model.create_sample_data(1000)
    model.train(data)
    
    # Test prediction
    test_patient = [45, 1, 28.5, 0, 1, 3, 6, 7, 7, 12]  # age, sex, bmi, diabetes, family_history, activity, diet, stress, sleep, fasting
    result = model.predict_sugar(test_patient)
    print(f"Predicted Sugar: {result}")

if __name__ == "__main__":
    main()