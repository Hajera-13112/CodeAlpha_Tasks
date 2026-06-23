"""
Unemployment Rate Analysis - Machine Learning Project

This script performs data cleaning, exploratory analysis, visualization,
and a simple ML forecasting/regression pipeline to investigate unemployment
rate trends and the impact of COVID-19.

Expect a CSV with at least two columns: a date column (named 'Date' or 'date')
and an unemployment rate column (named 'UnemploymentRate' or similar).

Usage:
  python unemployment_analysis.py --csv path/to/unemployment.csv
  python unemployment_analysis.py --csv data.csv --save-model models/unemp.joblib --no-plots

"""

import argparse
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.metrics import mean_absolute_error, mean_squared_error
import joblib
from statsmodels.tsa.seasonal import seasonal_decompose

sns.set(style='whitegrid')


def load_data(csv_path: str | None = None) -> pd.DataFrame:
    # Try default file if none provided
    if csv_path:
        path = Path(csv_path)
        if not path.exists():
            raise FileNotFoundError(f"CSV not found: {csv_path}")
        df = pd.read_csv(path)
    else:
        # No sample bundled; user must provide data
        raise ValueError('Please provide a CSV file with unemployment data via --csv')

    # Normalize column names
    df.columns = [c.strip() for c in df.columns]
    return df


def clean_and_prepare(df: pd.DataFrame, date_col_candidates=('Date', 'date', 'DATE')) -> pd.DataFrame:
    # Find date column
    date_col = None
    for c in date_col_candidates:
        if c in df.columns:
            date_col = c
            break
    if date_col is None:
        # try to find a datetime-like column
        for c in df.columns:
            if 'date' in c.lower():
                date_col = c
                break
    if date_col is None:
        raise ValueError('No date column found. Add a column named Date or date.')

    df[date_col] = pd.to_datetime(df[date_col])
    df = df.sort_values(by=date_col).reset_index(drop=True)

    # Find unemployment rate column (numeric)
    num_cols = df.select_dtypes(include=[float, int]).columns.tolist()
    # Remove index-like columns
    candidates = [c for c in num_cols if c.lower() not in ('id',)]
    if not candidates:
        # try fuzzy match
        for c in df.columns:
            if 'unem' in c.lower() or 'rate' in c.lower():
                candidates.append(c)
    if not candidates:
        raise ValueError('No numeric unemployment-rate-like column found.')

    target_col = candidates[0]

    df = df[[date_col, target_col]].rename(columns={date_col: 'Date', target_col: 'UnemploymentRate'})
    df['Date'] = pd.to_datetime(df['Date'])
    df = df.set_index('Date').asfreq('MS')  # monthly start frequency; fills missing months

    # Interpolate or fill missing values
    df['UnemploymentRate'] = df['UnemploymentRate'].interpolate(method='time').bfill().ffill()

    # Feature engineering: time features
    df['Year'] = df.index.year
    df['Month'] = df.index.month
    df['Month_sin'] = np.sin(2 * np.pi * df['Month'] / 12)
    df['Month_cos'] = np.cos(2 * np.pi * df['Month'] / 12)

    # COVID indicator: mark months from Mar 2020 through Dec 2021 as covid period (adjustable)
    df['IsCovidPeriod'] = ((df.index >= '2020-03-01') & (df.index <= '2021-12-31')).astype(int)

    # Lag features
    for lag in (1, 3, 12):
        df[f'lag_{lag}'] = df['UnemploymentRate'].shift(lag)

    # Rolling features
    df['roll_3_mean'] = df['UnemploymentRate'].rolling(3).mean()
    df['roll_12_mean'] = df['UnemploymentRate'].rolling(12).mean()

    df = df.dropna()
    return df


def exploratory_plots(df: pd.DataFrame, out_dir: Path | None = None):
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(12, 5))
    plt.plot(df.index, df['UnemploymentRate'], label='Unemployment Rate')
    plt.axvspan('2020-03-01', '2021-12-31', color='red', alpha=0.1, label='COVID Period')
    plt.title('Unemployment Rate Over Time')
    plt.legend()
    if out_dir:
        plt.savefig(out_dir / 'unemployment_trend.png')
    plt.show()

    # Seasonal decomposition
    try:
        decomp = seasonal_decompose(df['UnemploymentRate'], model='additive', period=12)
        fig = decomp.plot()
        fig.set_size_inches(10, 8)
        if out_dir:
            fig.savefig(out_dir / 'seasonal_decompose.png')
        plt.show()
    except Exception as e:
        print('Seasonal decomposition failed:', e)

    # Boxplot by month to inspect seasonality
    df_box = df.copy()
    df_box['Month'] = df_box.index.month
    plt.figure(figsize=(10, 5))
    sns.boxplot(x='Month', y='UnemploymentRate', data=df_box)
    plt.title('Monthly Distribution of Unemployment Rate')
    if out_dir:
        plt.savefig(out_dir / 'monthly_boxplot.png')
    plt.show()


def model_and_evaluate(df: pd.DataFrame, save_model: str | None = None, out_dir: Path | None = None):
    features = [c for c in df.columns if c not in ('UnemploymentRate', 'Year', 'Month')]
    X = df[features]
    y = df['UnemploymentRate']

    # Time-based split: last 20% as test
    n_test = max(6, int(0.2 * len(df)))
    X_train, X_test = X.iloc[:-n_test], X.iloc[-n_test:]
    y_train, y_test = y.iloc[:-n_test], y.iloc[-n_test:]

    model = RandomForestRegressor(n_estimators=200, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    print(f"Test MAE: {mae:.4f}, RMSE: {rmse:.4f}")

    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)

    # Plot actual vs predicted
    plt.figure(figsize=(10, 5))
    plt.plot(y_test.index, y_test.values, label='Actual')
    plt.plot(y_test.index, y_pred, label='Predicted')
    plt.title('Actual vs Predicted Unemployment Rate (Test)')
    plt.legend()
    if out_dir:
        plt.savefig(out_dir / 'actual_vs_predicted.png')
    plt.show()

    # Feature importance
    importances = model.feature_importances_
    fi = pd.DataFrame({'feature': features, 'importance': importances}).sort_values('importance', ascending=False)
    print('\nFeature importances:\n', fi)

    if out_dir:
        fi.to_csv(out_dir / 'feature_importances.csv', index=False)

    if save_model:
        joblib.dump({'model': model, 'features': features}, save_model)
        print(f'Model saved to {save_model}')

    # Cross-validated score with TimeSeriesSplit
    tscv = TimeSeriesSplit(n_splits=5)
    cv_scores = cross_val_score(model, X, y, cv=tscv, scoring='neg_mean_absolute_error')
    print(f'CV MAE (neg): {cv_scores.mean():.4f} ± {cv_scores.std():.4f}')

    return model, fi


def covid_impact_analysis(df: pd.DataFrame):
    # Compare mean unemployment before and during covid period
    pre = df.loc[df.index < '2020-03-01', 'UnemploymentRate']
    during = df.loc[(df.index >= '2020-03-01') & (df.index <= '2021-12-31'), 'UnemploymentRate']
    post = df.loc[df.index > '2021-12-31', 'UnemploymentRate']

    print('\nMean unemployment rates:')
    print('Pre-COVID (mean):', pre.mean() if not pre.empty else 'N/A')
    print('During COVID (mean):', during.mean() if not during.empty else 'N/A')
    print('Post-COVID (mean):', post.mean() if not post.empty else 'N/A')

    # Simple visualization
    plt.figure(figsize=(12, 5))
    plt.plot(df.index, df['UnemploymentRate'], label='Unemployment Rate')
    plt.axvspan('2020-03-01', '2021-12-31', color='red', alpha=0.1, label='COVID Period')
    plt.title('Unemployment Rate and COVID Period')
    plt.legend()
    plt.show()


def parse_args(argv=None):
    p = argparse.ArgumentParser(description='Unemployment analysis and ML pipeline')
    # Make --csv optional and default to the bundled sample CSV in the same folder
    default_sample = str((Path(__file__).parent / 'sample_unemployment.csv').resolve())
    p.add_argument('--csv', required=False, default=default_sample,
                   help=f'Path to unemployment CSV file (default: {default_sample})')
    p.add_argument('--save-model', help='Path to save trained model')
    p.add_argument('--out-dir', help='Output directory for plots and artifacts (only used if provided)', default=None)
    p.add_argument('--no-plots', action='store_true', help='Disable plotting')
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    df_raw = load_data(args.csv)
    df = clean_and_prepare(df_raw)

    out_dir = Path(args.out_dir) if args.out_dir else None

    if not args.no_plots:
        exploratory_plots(df, out_dir=out_dir)

    model, fi = model_and_evaluate(df, save_model=args.save_model, out_dir=out_dir)
    covid_impact_analysis(df)


if __name__ == '__main__':
    main()
