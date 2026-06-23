# Task3 - Car Price Prediction (Regression)

This project trains a regression model to predict car prices from features like
brand, horsepower, mileage, age, and goodwill.

Files:
- `car_price_regression.py` - main script
- `sample_cars.csv` - small synthetic dataset for testing
- `requirements.txt` - dependencies

Quick start:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r "Task3-Car Price Prediction\requirements.txt"
python "Task3-Car Price Prediction\car_price_regression.py" --csv "Task3-Car Price Prediction\sample_cars.csv"
```

Options:
- `--save-model models/car_price.joblib` to save the trained pipeline
- `--no-plots` to disable plotting

If you want a notebook version or additional feature engineering, tell me and
I'll add it.
