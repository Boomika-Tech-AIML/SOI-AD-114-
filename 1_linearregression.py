
from sklearn.linear_model import LinearRegression

# Training data
# [Area, Bedrooms, Age]
X = [
    [500, 1, 10],
    [700, 2, 8],
    [900, 2, 5],
    [1100, 3, 7],
    [1300, 3, 4],
    [1500, 3, 2],
    [1700, 4, 3],
    [2000, 4, 1]
]

# House prices in lakhs
y = [20, 28, 38, 45, 55, 65, 75, 90]

# Create and train model
model = LinearRegression()
model.fit(X, y)

# Get user input
area = float(input("Enter house area in sq.ft: "))
bedrooms = int(input("Enter number of bedrooms: "))
age = float(input("Enter house age in years: "))

# Predict house price
prediction = model.predict([[area, bedrooms, age]])

print("Predicted House Price: Rs.",
      round(prediction[0], 2), "Lakhs")
