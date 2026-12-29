
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

# Training dataset
# Age, Income, Credit Score, Loan Amount, Experience

X = [
    [25, 45000, 750, 200000, 3],
    [30, 60000, 800, 300000, 5],
    [22, 20000, 550, 500000, 1],
    [40, 80000, 850, 250000, 10],
    [35, 25000, 500, 600000, 2],
    [28, 55000, 780, 200000, 4],
    [45, 90000, 900, 400000, 15],
    [23, 18000, 450, 700000, 1],
    [32, 65000, 820, 250000, 7],
    [26, 30000, 600, 500000, 2]
]

# 1 = Approved, 0 = Rejected
y = [1, 1, 0, 1, 0, 1, 1, 0, 1, 0]

# Scale the data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Create KNN model
model = KNeighborsClassifier(n_neighbors=3)
model.fit(X_scaled, y)

# Get user input
print("LOAN APPROVAL PREDICTION")

age = int(input("Enter Age: "))
income = int(input("Enter Monthly Income: "))
credit = int(input("Enter Credit Score: "))
loan = int(input("Enter Loan Amount: "))
experience = int(input("Enter Experience (years): "))

# Prediction
user_input = [[age, income, credit, loan, experience]]
user_scaled = scaler.transform(user_input)

prediction = model.predict(user_scaled)

if prediction[0] == 1:
    print("Loan Prediction: APPROVED")
else:
    print("Loan Prediction: REJECTED")
