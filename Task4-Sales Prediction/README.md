# Task4 - Sales Prediction (ML)

This project predicts future sales using regression or time-series models.
It demonstrates data cleaning, feature engineering, modeling, and scenario
analysis to estimate how advertising spend impacts sales.

Files:
- `sales_prediction.py` - main script (regression and SARIMAX options)
- `sample_sales.csv` - sample dataset
- `requirements.txt` - dependencies

Quick start:
```powershell
pip install -r "Task4-Sales Prediction\requirements.txt"
python "Task4-Sales Prediction\sales_prediction.py" --csv "Task4-Sales Prediction\sample_sales.csv" --mode regression
```

Time-series forecast example:
```powershell
python "Task4-Sales Prediction\sales_prediction.py" --csv "Task4-Sales Prediction\sample_sales.csv" --mode ts --periods 6
```

Notes:
- The regression mode builds lag and rolling features and trains a RandomForestRegressor.
- The ts mode fits a SARIMAX model using `AdvertisingSpend` as exogenous input.
- Use `--save-model` to persist the trained model/pipeline.
- Use `--no-plots` to run without plotting (headless environments).

Next steps I can help with:
- Hyperparameter search and model selection
- Adding causal analysis of advertising (instrumental variables or uplift models)
- Converting to a Jupyter notebook for interactive exploration
