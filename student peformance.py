import pandas as pd
from sklearn.model_selection import train_test_split

# Create dataset
data = {
    "Study_Hours": [2, 4, 3, 5, 6, 7, 8, 9, 4, 6],
    "Attendance": [60, 70, 65, 80, 85, 90, 95, 98, 75, 88],
    "Department": ["CS", "IT", "CS", "IT", "ECE",
                   "CS", "ECE", "IT", "CS", "ECE"],
    "Marks": [40, 55, 45, 65, 70, 80, 85, 95, 60, 75]
}

df = pd.DataFrame(data)

# Display dataset
print(df)

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Encode Department
df = pd.get_dummies(df, columns=["Department"], dtype=int)

# Select X and Y
X = df.drop("Marks", axis=1)
y = df["Marks"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\nTraining Data:", X_train.shape)
print("Testing Data:", X_test.shape)

print("\nDataset Prepared Successfully!")