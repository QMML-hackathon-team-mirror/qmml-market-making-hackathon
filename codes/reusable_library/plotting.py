import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def plot_actual_vs_prediction(y_actual: pd.Series, y_pred: pd.Series):
    plt.figure(figsize=(8, 6))
    sns.scatterplot(x=y_actual.values.ravel(), y=y_pred.ravel(), alpha=0.5)
    plt.plot([y_actual.values.ravel().min(), y_actual.values.ravel().max()], [y_actual.values.ravel().min(), y_actual.values.ravel().max()], color='red', lw=2)
    plt.xlabel('Actual Values')
    plt.ylabel('Predicted Value')
    plt.title('Actual vs Predicted for all the features')
    plt.show()