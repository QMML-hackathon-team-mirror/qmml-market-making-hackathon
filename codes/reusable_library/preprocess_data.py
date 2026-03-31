import pandas as pd

from sklearn.model_selection import train_test_split
from typing import (
    List,
    Optional,
    Tuple, 
)


def split_dataset(df: pd.DataFrame, feature_cols: Optional[List[str]] = None) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if feature_cols is None:
        feature_cols = [c for c in df.columns if c != 'target']

    X = df[feature_cols]
    y = df[['target']]

    # Split 90:10 (train:test)
    return train_test_split(X, y, test_size=0.1, random_state=42)


def clip_outliers(train_df, test_df, columns):
    train_clipped = train_df.copy()
    test_clipped = test_df.copy()
    
    for col in columns:
        # Calculate bounds using ONLY training data
        Q1 = train_df[col].quantile(0.25)
        Q3 = train_df[col].quantile(0.75)
        IQR = Q3 - Q1
        
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        # Clip Training Data
        train_clipped[col] = train_clipped[col].clip(lower=lower_bound, upper=upper_bound)
        
        # Clip Test Data using Training Bounds
        test_clipped[col] = test_clipped[col].clip(lower=lower_bound, upper=upper_bound)
        
        print(f"{col}: Clipping at [{lower_bound:.2f}, {upper_bound:.2f}]")
        
    return train_clipped, test_clipped

