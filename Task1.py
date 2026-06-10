# IRIS FLOWER CLASSIFICATION PROJECT
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


df = pd.read_csv("C:/Users/Hajera Tabassum/Downloads/Iris.csv")

print("\n========== FIRST 5 RECORDS ==========\n")
print(df.head())

print("\n========== DATASET INFO ==========\n")
print(df.info())

print("\n========== STATISTICAL SUMMARY ==========\n")
print(df.describe())

print("\n========== MISSING VALUES ==========\n")
print(df.isnull().sum())
plt.figure(figsize=(8,5))
sns.countplot(x='Species', data=df)
plt.title("Distribution of Iris Species")
plt.xlabel("Species")
plt.ylabel("Count")
plt.show()

species_counts = df['Species'].value_counts()

plt.figure(figsize=(7,7))
plt.pie(
    species_counts,
    labels=species_counts.index,
    autopct='%1.1f%%'
)
plt.title("Species Distribution")
plt.show()
plt.figure(figsize=(8,6))

sns.scatterplot(
    x='PetalLengthCm',
    y='PetalWidthCm',
    hue='Species',
    data=df,
    s=100
)

plt.title("Petal Length vs Petal Width")
plt.show()
plt.figure(figsize=(8,6))

sns.scatterplot(
    x='SepalLengthCm',
    y='SepalWidthCm',
    hue='Species',
    data=df,
    s=100
)

plt.title("Sepal Length vs Sepal Width")
plt.show()
df.drop(['Id'], axis=1).hist(
    figsize=(12,8),
    bins=20
)

plt.suptitle("Feature Distributions")
plt.show()

features = [
    'SepalLengthCm',
    'SepalWidthCm',
    'PetalLengthCm',
    'PetalWidthCm'
]

for feature in features:
    plt.figure(figsize=(8,5))
    sns.boxplot(
        x='Species',
        y=feature,
        data=df
    )
    plt.title(f"{feature} by Species")
    plt.show()
plt.figure(figsize=(8,5))

sns.violinplot(
    x='Species',
    y='PetalLengthCm',
    data=df
)

plt.title("Petal Length Distribution")
plt.show()
sns.pairplot(
    df.drop('Id', axis=1),
    hue='Species'
)

plt.show()
plt.figure(figsize=(8,6))

corr = df.drop(
    ['Id'],
    axis=1
).select_dtypes(include=np.number).corr()

sns.heatmap(
    corr,
    annot=True,
    cmap='coolwarm'
)

plt.title("Correlation Heatmap")
plt.show()
X = df.drop(
    ['Id', 'Species'],
    axis=1
)

y = df['Species']
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)
y_pred = model.predict(X_test)

accuracy = accuracy_score(
    y_test,
    y_pred
)

print("\n========== MODEL ACCURACY ==========\n")
print("Accuracy :", round(accuracy*100,2), "%")

print("\n========== CLASSIFICATION REPORT ==========\n")
print(
    classification_report(
        y_test,
        y_pred
    )
)

cm = confusion_matrix(
    y_test,
    y_pred
)

plt.figure(figsize=(7,5))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=model.classes_,
    yticklabels=model.classes_
)

plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()


importance = model.feature_importances_

feature_importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': importance
})

feature_importance = feature_importance.sort_values(
    by='Importance',
    ascending=False
)

print("\n========== FEATURE IMPORTANCE ==========\n")
print(feature_importance)

plt.figure(figsize=(8,5))

sns.barplot(
    x='Importance',
    y='Feature',
    data=feature_importance
)

plt.title("Feature Importance")
plt.show()
print("\n========== SAMPLE PREDICTIONS ==========\n")

results = pd.DataFrame({
    'Actual': y_test,
    'Predicted': y_pred
})

print(results.head(10))

print("\nProject Completed Successfully!")