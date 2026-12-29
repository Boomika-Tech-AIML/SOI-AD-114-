
from sklearn.tree import DecisionTreeClassifier

# Training data
X = [
    [30000, 8],
    [40000, 8],
    [50000, 16],
    [60000, 16],
    [70000, 16],
    [80000, 32]
]

# 1 = Suitable, 0 = Not Suitable
y = [0, 0, 1, 1, 1, 1]

# Create model
model = DecisionTreeClassifier()
model.fit(X, y)

# Get user input
budget = int(input("Enter your budget: "))
ram = int(input("Enter RAM (GB): "))

# Prediction
result = model.predict([[budget, ram]])

if result[0] == 1:
    print("Laptop is Suitable to Buy!")
else:
    print("Laptop is Not Suitable to Buy!")
