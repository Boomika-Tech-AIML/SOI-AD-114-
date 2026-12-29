
import pandas as pd
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

# Create dataset
data = {
    'Battery_Capacity': [100, 95, 90, 85, 80, 75, 70, 65, 60, 55],
    'Charging_Cycles': [50, 100, 150, 200, 300, 500, 600, 700, 850, 1000],
    'Temperature': [25, 27, 28, 29, 30, 35, 38, 40, 42, 45],
    'Health': ['Good', 'Good', 'Good', 'Good', 'Good',
               'Poor', 'Poor', 'Poor', 'Poor', 'Poor']
}

df = pd.DataFrame(data)

# Separate input and output
X = df[['Battery_Capacity', 'Charging_Cycles', 'Temperature']]
y = df['Health']

# Train SVM model
model = make_pipeline(StandardScaler(), SVC(kernel='linear'))
model.fit(X, y)

# Get user input
print("Mobile Battery Health Prediction")

capacity = float(input("Enter Battery Capacity (%): "))
cycles = int(input("Enter Charging Cycles: "))
temperature = float(input("Enter Battery Temperature (°C): "))

# Predict
result = model.predict([[capacity, cycles, temperature]])

print("Battery Health:", result[0])
