import numpy as np
import pandas as pd

from sklearn.metrics import (
    mean_squared_error, 
    r2_score, 
    mean_absolute_error,
)
from typing import (
    Dict,
    List,
)


def collect_performance_metrics(
    model_name: str, 
    y_actual: pd.Series, 
    y_pred: pd.Series,
    results: List[Dict],
) -> List[Dict]:
    mse=mean_squared_error(y_actual, y_pred)

    # Collect performance metrics to compare models
    results.append({
        'Model': model_name,
        'R2': r2_score(y_actual, y_pred),
        'MSE': mse,
        'RMSE': np.sqrt(mse),
        'MAE': mean_absolute_error(y_actual, y_pred),
    })
    return results


def log_prediction(prediction: float, rmse: float):
    print("=" * 55)
    print(f"  Hackathon Prediction: {prediction:.4f}")
    print("=" * 55)
    print(f"  {'Interval':<10} {'Sigma':<10} {'Lower':<10} {'Upper':<10} {'Coverage'}")
    print("-" * 55)
    for n, coverage in [(1, "68.0%"), (2, "95.0%"), (3, "99.7%")]:
        sigma = n * rmse
        print(f"  {f'±{n}σ':<10} {sigma:<10.4f} {prediction-sigma:<10.4f} {prediction+sigma:<10.4f} {coverage}")
    print("=" * 55)
        