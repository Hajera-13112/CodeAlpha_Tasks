"""
Car Price Prediction - Regression ML Pipeline

Usage:
  python car_price_regression.py --csv path/to/cars.csv
  python car_price_regression.py --csv sample_cars.csv --save-model models/car_price.joblib --no-plots

Expect a CSV with columns like: Brand, Horsepower, Mileage, Age, Goodwill, Price
"""

import argparse
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

sns.set(style='whitegrid')


def load_data(path: str | None = None) -> pd.DataFrame:
    if path and Path(path).exists():
        return pd.read_csv(path)
    raise FileNotFoundError('CSV file not found. Provide --csv path to data file.')


def build_pipeline(numeric_features, categorical_features):
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])

    preprocessor = ColumnTransformer(transformers=[
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features)
    ])

    model = RandomForestRegressor(random_state=42)

    pipeline = Pipeline(steps=[('preprocessor', preprocessor), ('model', model)])
    return pipeline


def evaluate_model(pipeline, X_train, X_test, y_train, y_test, no_plots=False):
    pipeline.fit(X_train, y_train)
    preds = pipeline.predict(X_test)

    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2 = r2_score(y_test, preds)

    print(f"MAE: {mae:.3f}, RMSE: {rmse:.3f}, R2: {r2:.3f}")

    if not no_plots:
        plt.figure(figsize=(8, 5))
        plt.scatter(y_test, preds, alpha=0.7)
        plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
        plt.xlabel('Actual Price')
        plt.ylabel('Predicted Price')
        plt.title('Actual vs Predicted')
        plt.show()

        # Additional visualizations
        try:
            plot_additional_visuals(X_test, y_test, preds, pipeline)
        except Exception:
            pass

    # Feature importances for RandomForest
    try:
        model = pipeline.named_steps['model']
        pre = pipeline.named_steps['preprocessor']
        # get feature names
        cat_cols = pre.named_transformers_['cat'].named_steps['onehot'].get_feature_names_out()
        num_cols = pre.transformers_[0][2]
        feature_names = list(num_cols) + list(cat_cols)
        importances = model.feature_importances_
        fi = pd.Series(importances, index=feature_names).sort_values(ascending=False)
        print('\nTop features:\n', fi.head(10))
    except Exception:
        pass

    return pipeline, {'mae': mae, 'rmse': rmse, 'r2': r2}


def plot_additional_visuals(X_test, y_test, preds, pipeline):
    # Correlation heatmap for numeric features
    num_df = X_test.select_dtypes(include=[np.number]).copy()
    num_df['Price'] = y_test.values
    plt.figure(figsize=(8, 6))
    sns.heatmap(num_df.corr(), annot=True, cmap='coolwarm')
    plt.title('Correlation Matrix (numeric features + Price)')
    plt.show()

    # Price distribution
    plt.figure(figsize=(8, 4))
    sns.histplot(y_test, kde=True)
    plt.title('Price Distribution (Test set)')
    plt.xlabel('Price')
    plt.show()

    # Boxplot: Price by Brand
    if 'Brand' in X_test.columns:
        plt.figure(figsize=(10, 5))
        df_box = X_test.copy()
        df_box['Price'] = y_test.values
        sns.boxplot(x='Brand', y='Price', data=df_box)
        plt.title('Price by Brand (Test set)')
        plt.xticks(rotation=45)
        plt.show()

    # Residuals
    residuals = y_test.values - preds
    plt.figure(figsize=(8, 4))
    sns.histplot(residuals, kde=True)
    plt.title('Residuals Distribution')
    plt.xlabel('Residual (Actual - Predicted)')
    plt.show()

    # Residuals vs Predicted
    plt.figure(figsize=(8, 5))
    plt.scatter(preds, residuals, alpha=0.7)
    plt.axhline(0, color='r', linestyle='--')
    plt.xlabel('Predicted')
    plt.ylabel('Residual')
    plt.title('Residuals vs Predicted')
    plt.show()

    # Feature importances bar plot (if available)
    try:
        model = pipeline.named_steps['model']
        pre = pipeline.named_steps['preprocessor']
        cat_cols = pre.named_transformers_['cat'].named_steps['onehot'].get_feature_names_out(pre.transformers_[1][2])
        num_cols = list(pre.transformers_[0][2])
        feature_names = num_cols + list(cat_cols)
        importances = model.feature_importances_
        fi = pd.Series(importances, index=feature_names).sort_values(ascending=False)

        plt.figure(figsize=(8, 6))
        sns.barplot(x=fi.values, y=fi.index)
        plt.title('Feature Importances')
        plt.xlabel('Importance')
        plt.show()
    except Exception:
        pass


def parse_args(argv=None):
    p = argparse.ArgumentParser(description='Car price regression')
    p.add_argument('--csv', required=True, help='Path to cars CSV')
    p.add_argument('--save-model', help='Path to save trained model')
    p.add_argument('--no-plots', action='store_true', help='Disable plotting')
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    df = load_data(args.csv)

    # Expected columns
    expected = ['Brand', 'Horsepower', 'Mileage', 'Age', 'Goodwill', 'Price']
    for col in expected:
        if col not in df.columns:
            raise ValueError(f"Missing expected column: {col}")

    X = df[['Brand', 'Horsepower', 'Mileage', 'Age', 'Goodwill']]
    y = df['Price']

    numeric_features = ['Horsepower', 'Mileage', 'Age', 'Goodwill']
    categorical_features = ['Brand']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    pipeline = build_pipeline(numeric_features, categorical_features)

    pipeline, metrics = evaluate_model(pipeline, X_train, X_test, y_train, y_test, no_plots=args.no_plots)

    # Cross-validation
    cv_scores = cross_val_score(pipeline, X, y, cv=5, scoring='neg_mean_absolute_error')
    print(f"5-fold CV MAE (neg): {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")

    if args.save_model:
        Path(args.save_model).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(pipeline, args.save_model)
        print(f"Model saved to {args.save_model}")


if __name__ == '__main__':
    main()
