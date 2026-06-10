import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# LOAD DATASET


df = pd.read_csv("Advertising.csv")

print("=" * 60)
print("SALES PREDICTION PROJECT")
print("=" * 60)

print("\nFirst 5 Rows:")
print(df.head())

print("\nDataset Shape:", df.shape)


# DATA CLEANING
# Remove unnecessary index column if present
if "Unnamed: 0" in df.columns:
    df.drop("Unnamed: 0", axis=1, inplace=True)

print("\nMissing Values:")
print(df.isnull().sum())

# Remove duplicates
df.drop_duplicates(inplace=True)

# DATA EXPLORATION

print("\nStatistical Summary:")
print(df.describe())


# CORRELATION HEATMAP
plt.figure(figsize=(8, 6))

sns.heatmap(
    df.corr(),
    annot=True,
    cmap="coolwarm"
)

plt.title("Correlation Heatmap")
plt.show()


# SALES VS ADVERTISING
plt.figure(figsize=(6, 4))
sns.scatterplot(x=df["TV"], y=df["Sales"])
plt.title("TV Advertising vs Sales")
plt.show()

plt.figure(figsize=(6, 4))
sns.scatterplot(x=df["Radio"], y=df["Sales"])
plt.title("Radio Advertising vs Sales")
plt.show()

plt.figure(figsize=(6, 4))
sns.scatterplot(x=df["Newspaper"], y=df["Sales"])
plt.title("Newspaper Advertising vs Sales")
plt.show()


# FEATURES & TARGET

X = df[["TV", "Radio", "Newspaper"]]
y = df["Sales"]

# TRAIN TEST SPLIT

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# MODEL TRAINING
model = LinearRegression()

model.fit(X_train, y_train)

# PREDICTION
y_pred = model.predict(X_test)


# MODEL EVALUATION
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

# FEATURE IMPORTANCE
importance = pd.DataFrame({
    "Feature": X.columns,
    "Coefficient": model.coef_
})

print("\nAdvertising Impact:")
print(importance)

plt.figure(figsize=(8, 5))

sns.barplot(
    x="Feature",
    y="Coefficient",
    data=importance
)

plt.title("Impact of Advertising Channels on Sales")
plt.show()
# ACTUAL VS PREDICTED


plt.figure(figsize=(8, 6))

plt.scatter(y_test, y_pred)

plt.xlabel("Actual Sales")
plt.ylabel("Predicted Sales")
plt.title("Actual vs Predicted Sales")

plt.show()


# SAMPLE PREDICTIONS
results = pd.DataFrame({
    "Actual Sales": y_test.values,
    "Predicted Sales": y_pred
})

print("\nSample Predictions:")
print(results.head(10))


# USER INPUT PREDICTION
print("\n")
print("=" * 60)
print("SALES FORECASTING")
print("=" * 60)

tv = float(input("TV Advertising Budget: "))
radio = float(input("Radio Advertising Budget: "))
newspaper = float(input("Newspaper Advertising Budget: "))

new_data = pd.DataFrame({
    "TV": [tv],
    "Radio": [radio],
    "Newspaper": [newspaper]
})

future_sales = model.predict(new_data)

print(
    "\nPredicted Sales:",
    round(float(future_sales[0]), 2)
)

# BUSINESS INSIGHTS

print("\n" + "=" * 60)
print("BUSINESS INSIGHTS")
print("=" * 60)

best_channel = importance.loc[
    importance["Coefficient"].idxmax(),
    "Feature"
]

print(f"\nMost Effective Advertising Channel: {best_channel}")

print("\nRecommendations:")
print("1. Increase spending on the highest-impact channel.")
print("2. Optimize budget allocation across advertising platforms.")
print("3. Track campaign performance regularly.")
print("4. Use predictive analytics before launching campaigns.")
print("5. Focus investments on channels producing the highest ROI.")

print("\nProject Completed Successfully!")