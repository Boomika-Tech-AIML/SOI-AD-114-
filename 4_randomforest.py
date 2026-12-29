from sklearn.ensemble import RandomForestClassifier

# Training data
X = [
    [35, 40, 10],
    [30, 50, 12],
    [25, 80, 20],
    [22, 90, 15],
    [32, 45, 8],
    [20, 95, 25],
    [28, 85, 18],
    [36, 30, 5]
]

# 0 = No Rain, 1 = Rain
y = [0, 0, 1, 1, 0, 1, 1, 0]

# Create model
model = RandomForestClassifier(n_estimators=10, random_state=42)

# Train model
model.fit(X, y)

# Get user input
temp = float(input("Enter Temperature: "))
humidity = float(input("Enter Humidity: "))
wind = float(input("Enter Wind Speed: "))

# Prediction
prediction = model.predict([[temp, humidity, wind]])

if prediction[0] == 1:
    print("Weather Prediction: RAIN")
else:
    print("Weather Prediction: NO RAIN")