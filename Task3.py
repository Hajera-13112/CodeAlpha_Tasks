import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ==================================================
# LOAD DATASET
# ==================================================

df = pd.read_csv("car data.csv")

print("=" * 60)
print("CAR PRICE PREDICTION PROJECT")
print("=" * 60)

print("\nFirst 5 Rows:")
print(df.head())

print("\nDataset Shape:", df.shape)

# ==================================================
# DATA CLEANING
# ==================================================

print("\nMissing Values:")
print(df.isnull().sum())

# Remove duplicates
df.drop_duplicates(inplace=True)

# ==================================================
# FEATURE ENGINEERING
# ==================================================

current_year = 2025

# Create Car Age Feature
df["Car_Age"] = current_year - df["Year"]

# Remove unnecessary columns
df.drop(["Car_Name", "Year"], axis=1, inplace=True)

# ==================================================
# ENCODE CATEGORICAL FEATURES
# ==================================================

fuel_encoder = LabelEncoder()
selling_encoder = LabelEncoder()
transmission_encoder = LabelEncoder()

df["Fuel_Type"] = fuel_encoder.fit_transform(df["Fuel_Type"])
df["Selling_type"] = selling_encoder.fit_transform(df["Selling_type"])
df["Transmission"] = transmission_encoder.fit_transform(df["Transmission"])

# ==================================================
# DATASET INFORMATION
# ==================================================

print("\nDataset Information:")
print(df.info())

print("\nStatistical Summary:")
print(df.describe())

# ==================================================
# CORRELATION HEATMAP
# ==================================================

plt.figure(figsize=(10, 6))

sns.heatmap(
    df.corr(),
    annot=True,
    cmap="coolwarm"
)

plt.title("Correlation Heatmap")
plt.show()

# ==================================================
# FEATURES AND TARGET
# ==================================================

X = df.drop("Selling_Price", axis=1)
y = df["Selling_Price"]

print("\nTraining Features:")
print(X.columns.tolist())

# ==================================================
# TRAIN TEST SPLIT
# ==================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ==================================================
# MODEL TRAINING
# ==================================================

model = RandomForestRegressor(
    n_estimators=200,
    random_state=42
)

model.fit(X_train, y_train)

# ==================================================
# PREDICTIONS
# ==================================================

y_pred = model.predict(X_test)

# ==================================================
# MODEL EVALUATION
# ==================================================

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\n" + "=" * 60)
print("MODEL PERFORMANCE")
print("=" * 60)

print("MAE :", round(mae, 3))
print("MSE :", round(mse, 3))
print("RMSE:", round(rmse, 3))
print("R² Score:", round(r2, 4))

# ==================================================
# FEATURE IMPORTANCE
# ==================================================

importance = pd.Series(
    model.feature_importances_,
    index=X.columns
).sort_values(ascending=False)

print("\nFeature Importance:")
print(importance)

plt.figure(figsize=(10, 6))

sns.barplot(
    x=importance.values,
    y=importance.index
)

plt.title("Feature Importance")
plt.xlabel("Importance Score")
plt.ylabel("Features")

plt.show()

# ==================================================
# ACTUAL VS PREDICTED
# ==================================================

plt.figure(figsize=(8, 6))

plt.scatter(y_test, y_pred)

plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Actual vs Predicted Car Prices")

plt.show()

# ==================================================
# SAMPLE PREDICTIONS TABLE
# ==================================================

results = pd.DataFrame({
    "Actual Price": y_test.values,
    "Predicted Price": y_pred
})

print("\nSample Predictions:")
print(results.head(10))

# ==================================================
# USER INPUT PREDICTION
# ==================================================

print("\n")
print("=" * 60)
print("CAR PRICE PREDICTION")
print("=" * 60)

present_price = float(input("Present Price (Lakhs): "))
driven_kms = int(input("Driven Kilometers: "))
fuel_type = int(input("Fuel Type (0=CNG, 1=Diesel, 2=Petrol): "))
selling_type = int(input("Selling Type (0=Dealer, 1=Individual): "))
transmission = int(input("Transmission (0=Automatic, 1=Manual): "))
owner = int(input("Number of Previous Owners: "))
car_age = int(input("Car Age: "))

# Create DataFrame using EXACT feature names
sample_car = pd.DataFrame({
    "Present_Price": [present_price],
    "Driven_kms": [driven_kms],
    "Fuel_Type": [fuel_type],
    "Selling_type": [selling_type],
    "Transmission": [transmission],
    "Owner": [owner],
    "Car_Age": [car_age]
})

# Match training feature order
sample_car = sample_car[X.columns]

print("\nPrediction Features:")
print(sample_car.columns.tolist())

# Prediction
prediction = model.predict(sample_car)

print(
    "\nPredicted Selling Price:",
    round(float(prediction[0]), 2),
    "Lakhs"
)

print("\nProject Completed Successfully!")