import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ==========================
# LOAD DATASET
# ==========================

df = pd.read_csv("House Price Prediction Dataset.csv")

print("Dataset Shape:", df.shape)
print("\nFirst 5 Rows:")
print(df.head())

# ==========================
# CHECK MISSING VALUES
# ==========================

print("\nMissing Values:")
print(df.isnull().sum())

# ==========================
# ENCODE CATEGORICAL COLUMNS
# ==========================

le = LabelEncoder()

df["Location"] = le.fit_transform(df["Location"])
df["Condition"] = le.fit_transform(df["Condition"])
df["Garage"] = le.fit_transform(df["Garage"])

# ==========================
# FEATURES & TARGET
# ==========================

X = df.drop(["Id", "Price"], axis=1)

y = df["Price"]

# ==========================
# TRAIN TEST SPLIT
# ==========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ==========================
# MODEL TRAINING
# ==========================

model = LinearRegression()

model.fit(X_train, y_train)

# ==========================
# PREDICTIONS
# ==========================

y_pred = model.predict(X_test)

# ==========================
# EVALUATION
# ==========================

mae = mean_absolute_error(y_test, y_pred)

mse = mean_squared_error(y_test, y_pred)

rmse = mse ** 0.5

r2 = r2_score(y_test, y_pred)

print("\nModel Performance")

print(f"MAE  : {mae:.2f}")
print(f"RMSE : {rmse:.2f}")
print(f"R² Score : {r2:.4f}")

# ==========================
# SAVE PREDICTIONS
# ==========================

results = pd.DataFrame({
    "Actual Price": y_test,
    "Predicted Price": y_pred
})

results.to_csv(
    "Predicted_Prices.csv",
    index=False
)

# ==========================
# ACTUAL VS PREDICTED
# ==========================

plt.figure(figsize=(8,5))

plt.plot(
    y_test.values[:50],
    label="Actual Price"
)

plt.plot(
    y_pred[:50],
    label="Predicted Price"
)

plt.title("Actual vs Predicted House Prices")

plt.xlabel("Houses")

plt.ylabel("Price")

plt.legend()

plt.savefig(
    "screenshots/actual_vs_predicted.png"
)

plt.show()

# ==========================
# SCATTER PLOT
# ==========================

plt.figure(figsize=(8,5))

plt.scatter(
    y_test,
    y_pred
)

plt.xlabel("Actual Price")

plt.ylabel("Predicted Price")

plt.title("Prediction Scatter Plot")

plt.savefig(
    "screenshots/prediction_scatter.png"
)

plt.show()

# ==========================
# FEATURE IMPORTANCE
# ==========================

importance = pd.DataFrame({
    "Feature": X.columns,
    "Coefficient": model.coef_
})

importance = importance.sort_values(
    by="Coefficient",
    ascending=False
)

plt.figure(figsize=(8,5))

plt.bar(
    importance["Feature"],
    importance["Coefficient"]
)

plt.xticks(rotation=45)

plt.title("Feature Importance")

plt.tight_layout()

plt.savefig(
    "screenshots/feature_importance.png"
)

plt.show()

print("\nProject Completed Successfully!")