
import pandas as pd
from sklearn.linear_model import LogisticRegression

# Dataset
data = {
    'Study_Hours': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    'Result': [0, 0, 0, 0, 0, 1, 1, 1, 1, 1]
}

df = pd.DataFrame(data)

# Input and Output
X = df[['Study_Hours']]
y = df['Result']

# Train model
model = LogisticRegression()
model.fit(X, y)

# Get user input
hours = float(input("Enter study hours: "))

# Predict
prediction = model.predict(
    pd.DataFrame({'Study_Hours': [hours]})
)

# Display result
if prediction[0] == 1:
    print("Student will PASS")
else:
    print("Student will FAIL")
