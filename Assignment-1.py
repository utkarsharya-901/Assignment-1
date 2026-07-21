import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ==========================================
# Task 1: Data Understanding
# ==========================================
print("--- Task 1: Data Understanding ---")
# 1. Load the dataset using Pandas
df = pd.read_csv('insurance.csv')

# 2. Display the first five records
print("\nFirst 5 Records:")
print(df.head())

# 3. Identify Features
print("\nFeature Identification:")
print("- Numerical features: age, bmi, children")
print("- Categorical features: sex, smoker, region")
print("- Target variable: charges")

# ==========================================
# Task 2: Data Preprocessing
# ==========================================
print("\n--- Task 2: Data Preprocessing ---")
# Check for missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Encode categorical variables (sex, smoker, region) using One-Hot Encoding
df_encoded = pd.get_dummies(df, columns=['sex', 'smoker', 'region'], drop_first=True)

# Split the dataset into 80% training and 20% testing
X = df_encoded.drop('charges', axis=1)
y = df_encoded['charges']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("\nData splitting completed (80% train, 20% test).")

# ==========================================
# Task 3: Model Development
# ==========================================
# Build a Multiple Linear Regression model
model = LinearRegression()

# Train the model
model.fit(X_train, y_train)

# Predict the charges for the test dataset
y_pred = model.predict(X_test)

# ==========================================
# Task 4: Model Evaluation
# ==========================================
print("\n--- Task 4: Model Evaluation ---")
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"Mean Absolute Error (MAE): {mae:.2f}")
print(f"Mean Squared Error (MSE): {mse:.2f}")
print(f"R-squared (R2) Score: {r2:.4f}")

# Actual vs Predicted scatter plot
plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_pred, alpha=0.7, color='blue', label='Predictions')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], '--r', linewidth=2, label='Perfect Fit')
plt.xlabel('Actual Charges')
plt.ylabel('Predicted Charges')
plt.title('Actual vs Predicted Medical Insurance Charges')
plt.legend()
plt.show()
