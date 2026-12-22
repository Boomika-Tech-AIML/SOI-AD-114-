
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 1. Create Dataset
data = {
    'Study_Hours': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    'Exam_Marks': [35, 40, 50, 55, 65, 70, 75, 85, 90, 95]
}

df = pd.DataFrame(data)

print("STUDENT DATASET")
print(df)

# 2. Independent and Dependent Variables
X = df[['Study_Hours']]
y = df['Exam_Marks']

# 3. Train Linear Regression Model
model = LinearRegression()
model.fit(X, y)

# 4. Predict Exam Marks
y_pred = model.predict(X)

df['Predicted_Marks'] = y_pred

print("\nPREDICTED RESULTS")
print(df.round(2))

# 5. Visualize Linear Regression
plt.figure(figsize=(8, 5))

plt.scatter(X, y, color='blue', label='Actual Marks')
plt.plot(X, y_pred, color='red', label='Regression Line')

plt.xlabel('Study Hours')
plt.ylabel('Exam Marks')
plt.title('Study Hours vs Exam Marks')
plt.legend()
plt.grid(True)

plt.show()

# 6. Model Evaluation
print("\nMODEL EVALUATION")
print("Slope:", model.coef_[0])
print("Intercept:", model.intercept_)
print("MAE:", mean_absolute_error(y, y_pred))
print("MSE:", mean_squared_error(y, y_pred))
print("R2 Score:", r2_score(y, y_pred))

# Predict marks for a new student
hours = pd.DataFrame({'Study_Hours': [7.5]})
prediction = model.predict(hours)

print("\nPredicted marks for 7.5 study hours:", round(prediction[0], 2))
