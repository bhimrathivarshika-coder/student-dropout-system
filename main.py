# ====================================
# STUDENT DROPOUT PREDICTION SYSTEM
# ====================================

# Step 1: Import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Heading
print("\n====================================")
print(" STUDENT DROPOUT PREDICTION SYSTEM ")
print("====================================")

# Step 2: Load dataset
data = pd.read_csv("student_data.csv")

# Step 3: Show dataset
print("\n--- Dataset Preview ---")
print(data.head())

# Step 4: Check missing values
print("\n--- Checking Missing Values ---")
print(data.isnull().sum())

# Step 5: Separate features and target
X = data.drop("Dropout", axis=1)
y = data["Dropout"]

# Step 6: Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Step 7: Train Model
model = RandomForestClassifier(n_estimators=100)
model.fit(X_train, y_train)

# Step 8: Prediction
y_pred = model.predict(X_test)

# Step 9: Model Performance
print("\n===== MODEL PERFORMANCE =====")
print("Accuracy:", accuracy_score(y_test, y_pred))

print("\n--- Classification Report ---")
print(classification_report(y_test, y_pred))

print("\n--- Confusion Matrix ---")
print(confusion_matrix(y_test, y_pred))

# Step 10: Feature Importance Graph
print("\n--- Feature Importance Graph ---")
importances = model.feature_importances_
features = X.columns

plt.barh(features, importances)
plt.title("Feature Importance")
plt.xlabel("Importance")
plt.show()

# Step 11: Predict New Student
print("\n===== NEW STUDENT PREDICTION =====")

attendance = float(input("Enter Attendance: "))
marks1 = float(input("Enter Marks1: "))
marks2 = float(input("Enter Marks2: "))
marks3 = float(input("Enter Marks3: "))
backlogs = int(input("Enter Backlogs: "))

new_student = np.array([[attendance, marks1, marks2, marks3, backlogs]])

prediction = model.predict(new_student)

# Step 12: Result
if prediction[0] == 1:
    print("\n⚠️ Student is likely to DROP OUT")
else:
    print("\n✅ Student is NOT likely to drop out")