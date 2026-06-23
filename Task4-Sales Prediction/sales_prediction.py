"""
Sales Prediction - Task4

Predict future sales using regression or time-series models. The script supports
feature-based regression (RandomForest) and simple SARIMAX forecasting.

Usage:
  python sales_prediction.py --csv path/to/sales.csv --mode regression
  python sales_prediction.py --csv sample_sales.csv --mode ts --periods 6

Expect CSV columns: Date, Sales, AdvertisingSpend, Platform, Segment
"""

import argparse
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

import statsmodels.api as sm
from statsmodels.tsa.statespace.sarimax import SARIMAX

sns.set(style='whitegrid')


def load_data(path: str) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"CSV not found: {path}")
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    return df


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    if 'Date' not in df.columns:
        raise ValueError('CSV must include a Date column')
    df['Date'] = pd.to_datetime(df['Date'])
    df = df.sort_values('Date').reset_index(drop=True)

    # Ensure Sales column
    if 'Sales' not in df.columns:
        raise ValueError('CSV must include a Sales column')

    # Fill missing numeric values
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    for c in num_cols:
        df[c] = df[c].interpolate().bfill().ffill()

    # Feature engineering
    df['Month'] = df['Date'].dt.month
    df['Year'] = df['Date'].dt.year
    df['Ad_perc'] = df['AdvertisingSpend'] / (df['AdvertisingSpend'].mean() + 1e-9)

    # Lag features for time-aware models
    df['lag_1'] = df['Sales'].shift(1)
    df['lag_3'] = df['Sales'].shift(3)
    df = df.dropna().reset_index(drop=True)
    return df


def regression_pipeline(df: pd.DataFrame, save_model: str | None = None, no_plots=False):
    features = ['AdvertisingSpend', 'Platform', 'Segment', 'Month', 'Year', 'Ad_perc', 'lag_1', 'lag_3']
    X = df[features]
    y = df['Sales']

    numeric_features = ['AdvertisingSpend', 'Month', 'Year', 'Ad_perc', 'lag_1', 'lag_3']
    categorical_features = ['Platform', 'Segment']

    numeric_transformer = Pipeline([('imputer', SimpleImputer(strategy='median')), ('scaler', StandardScaler())])
    categorical_transformer = Pipeline([('imputer', SimpleImputer(strategy='constant', fill_value='missing')), ('onehot', OneHotEncoder(handle_unknown='ignore'))])

    preprocessor = ColumnTransformer([('num', numeric_transformer, numeric_features), ('cat', categorical_transformer, categorical_features)])

    model = RandomForestRegressor(n_estimators=200, random_state=42)
    pipeline = Pipeline([('pre', preprocessor), ('model', model)])

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)
    pipeline.fit(X_train, y_train)
    preds = pipeline.predict(X_test)

    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    print(f"Regression Test MAE: {mae:.3f}, RMSE: {rmse:.3f}")

    if not no_plots:
        plt.figure(figsize=(10,4))
        plt.plot(df['Date'].iloc[-len(y_test):], y_test, label='Actual')
        plt.plot(df['Date'].iloc[-len(y_test):], preds, label='Predicted')
        plt.title('Actual vs Predicted Sales (test)')
        plt.legend()
        plt.show()

        # additional Task4 visuals
        try:
            plot_sales_ad_trend(df)
            plot_rolling_sales(df)
            plot_platform_segment_heatmap(df)
        except Exception:
            pass

    if save_model:
        joblib.dump(pipeline, save_model)
        print(f"Saved regression pipeline to {save_model}")

    # Advertising impact scenario: increase ad spend by 10% on test set
    X_scenario = X_test.copy()
    X_scenario['AdvertisingSpend'] = X_scenario['AdvertisingSpend'] * 1.10
    scenario_preds = pipeline.predict(X_scenario)
    impact = scenario_preds.mean() - preds.mean()
    print(f"Estimated average sales change with +10% ad spend: {impact:.3f}")

    return pipeline


def plot_sales_ad_trend(df: pd.DataFrame):
    """Scatter of AdvertisingSpend vs Sales with trend line."""
    if 'AdvertisingSpend' not in df.columns or 'Sales' not in df.columns:
        return
    plt.figure(figsize=(8,5))
    sns.regplot(x='AdvertisingSpend', y='Sales', data=df, scatter_kws={'s':50, 'alpha':0.6}, line_kws={'color':'red'})
    plt.title('Advertising Spend vs Sales (with trend line)')
    plt.xlabel('Advertising Spend')
    plt.ylabel('Sales')
    plt.show()


def plot_rolling_sales(df: pd.DataFrame):
    """Plot short and long rolling averages of Sales to highlight trends."""
    s = df.set_index('Date')['Sales']
    roll3 = s.rolling(3).mean()
    roll12 = s.rolling(12).mean()
    plt.figure(figsize=(10,4))
    plt.plot(s.index, s.values, label='Monthly Sales', alpha=0.6)
    plt.plot(roll3.index, roll3.values, label='3-month MA')
    plt.plot(roll12.index, roll12.values, label='12-month MA')
    plt.title('Sales with Rolling Averages')
    plt.legend()
    plt.show()


def plot_platform_segment_heatmap(df: pd.DataFrame):
    """Heatmap of average Sales by Platform and Segment."""
    if 'Platform' not in df.columns or 'Segment' not in df.columns:
        return
    pivot = df.groupby(['Platform', 'Segment'])['Sales'].mean().unstack(fill_value=0)
    plt.figure(figsize=(8,4))
    sns.heatmap(pivot, annot=True, fmt='.0f', cmap='YlGnBu')
    plt.title('Average Sales by Platform and Segment')
    plt.ylabel('Platform')
    plt.xlabel('Segment')
    plt.show()


def ts_forecast(df: pd.DataFrame, periods: int = 6, save_model: str | None = None, no_plots=False):
    # Univariate SARIMAX using Sales series and AdvertisingSpend as exog
    series = df.set_index('Date')['Sales']
    exog = df.set_index('Date')['AdvertisingSpend']

    # Simple SARIMAX order; in real projects perform grid search or use auto_arima
    model = SARIMAX(series, order=(1,1,1), seasonal_order=(0,1,1,12), exog=exog)
    res = model.fit(disp=False)

    future_exog = exog.iloc[-periods:]
    # If not enough exog, repeat last value
    if len(future_exog) < periods:
        last = exog.iloc[-1]
        future_exog = pd.Series([last]*periods, index=pd.date_range(start=series.index[-1]+pd.offsets.MonthBegin(1), periods=periods, freq='MS'))

    forecast = res.predict(start=len(series), end=len(series)+periods-1, exog=future_exog)
    print("Forecast:\n", forecast)

    if not no_plots:
        plt.figure(figsize=(10,4))
        plt.plot(series.index, series.values, label='Historical')
        plt.plot(forecast.index, forecast.values, label='Forecast')
        plt.title('Sales Forecast (SARIMAX)')
        plt.legend()
        plt.show()

    if save_model:
        joblib.dump(res, save_model)
        print(f"Saved SARIMAX model to {save_model}")

    return res, forecast


def parse_args(argv=None):
    p = argparse.ArgumentParser(description='Sales prediction task')
    p.add_argument('--csv', required=True, help='Path to sales CSV')
    p.add_argument('--mode', choices=['regression','ts'], default='regression', help='Modeling mode')
    p.add_argument('--save-model', help='Path to save trained model')
    p.add_argument('--periods', type=int, default=6, help='Forecast periods for ts mode')
    p.add_argument('--no-plots', action='store_true', help='Disable plotting')
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    df = load_data(args.csv)
    df = preprocess(df)

    if args.mode == 'regression':
        regression_pipeline(df, save_model=args.save_model, no_plots=args.no_plots)
    else:
        ts_forecast(df, periods=args.periods, save_model=args.save_model, no_plots=args.no_plots)


if __name__ == '__main__':
    main()
