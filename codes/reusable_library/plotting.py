import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from scipy import stats


def plot_actual_vs_prediction(y_actual: pd.Series, y_pred: pd.Series):
    plt.figure(figsize=(8, 6))
    sns.scatterplot(x=y_actual.values.ravel(), y=y_pred.ravel(), alpha=0.5)
    plt.plot([y_actual.values.ravel().min(), y_actual.values.ravel().max()], [y_actual.values.ravel().min(), y_actual.values.ravel().max()], color='red', lw=2)
    plt.xlabel('Actual Values')
    plt.ylabel('Predicted Value')
    plt.title('Actual vs Predicted for all the features')
    plt.show()


def sort_features_and_plot_against_target(df: pd.DataFrame):
    # Sort each feature individually and plot the target variable against each
    # feature, including the corresponding regression line.

    all_feature_cols = [c for c in df.columns if c != 'target']
    feature_number = len(all_feature_cols)

    for i in range(feature_number):
        feature_name = 'col_'+str(i)

        sort_idx = np.argsort(df[feature_name].values)
        x_sorted = df[feature_name].values[sort_idx]
        y_sorted = df['target'].values[sort_idx]

        slope, intercept, r_value, _, _ = stats.linregress(x_sorted, y_sorted)

        y_pred = slope * x_sorted + intercept
        mae = np.mean(np.abs(y_sorted - y_pred))

        _, ax = plt.subplots(figsize=(10, 5))
        ax.plot(x_sorted, y_sorted, '.', alpha=0.8, markersize=2, label='Data')
        ax.plot(x_sorted, y_pred, 'g-', lw=2, label=f'w0={intercept:.3f}, w1={slope:.3f}, MAE={mae:.3f}, R²={r_value**2:.3f}')
        ax.set_xlabel(feature_name)
        ax.set_ylabel('target')
        ax.set_title('target = f('+feature_name+') — sorted')
        ax.legend()
        plt.tight_layout()
        plt.show()