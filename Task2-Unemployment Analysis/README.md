# Task2 - Unemployment Rate Analysis (ML)

This project analyzes unemployment rate data, investigates the COVID-19 impact,
explores seasonal patterns, and builds a simple ML model to forecast/nowcast
unemployment rates using lag and time-based features.

Files:
- `unemployment_analysis.py` - main script (cleaning, EDA, modeling)
- `requirements.txt` - Python dependencies

CSV format expectations:
- A date column named `Date` (or containing 'date' in header)
- A numeric unemployment rate column (header containing 'unem' or 'rate')
- Monthly data is expected; script will resample to monthly frequency if needed.

Quick start:
1. Install dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r "Task2-Unemployment Analysis\requirements.txt"
```

2. Run the analysis:

```powershell
python "Task2-Unemployment Analysis\unemployment_analysis.py" --csv path\to\unemployment.csv
```

Options:
- `--save-model models/unemp.joblib` to persist a trained model
- `--out-dir outputs` to save plots and artifacts (only used if provided)
- `--no-plots` to disable plotting (useful for headless environments)

What the script does:
- Cleans and interpolates missing monthly values
- Adds lag and rolling features
- Visualizes trends and seasonal decomposition
- Trains a `RandomForestRegressor` on past data and evaluates on recent months
- Compares mean unemployment pre/during/post COVID period and plots the overlay

If you want, I can:
- Add a Jupyter notebook version for interactive exploration
- Add Prophet/ARIMA forecasting instead of the Random Forest
- Run the script here (if you upload a sample CSV)
