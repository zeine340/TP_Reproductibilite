import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from typing import Tuple, Dict, Any

def clean_data(df: pd.DataFrame, config: Dict[str, Any])-> pd.DataFrame:
    df_clean = df.copy()
    handle_missing = config['preprocessing']['handle_missing']
    threshold = config['preprocessing']['outlier_threshold']
    target_column = config['data']['target_column']

    # 1. Gestion des valeurs manquantes
    for col in df_clean.columns:
        if df_clean[col].isnull().any():
            if handle_missing == 'median':
                median_value = df_clean[col].median()
                df_clean[col].fillna(median_value, inplace=True)

    # 2. Gestion des valeurs aberrantes (Outliers via IQR)
    numeric_cols = df_clean.select_dtypes(include=[np.number]).columns

    for col in numeric_cols:
        if col != target_column:
            Q1 = df_clean[col].quantile(0.25)
            Q3 = df_clean[col].quantile(0.75)
            IQR = Q3- Q1
            lower = Q1 - threshold * IQR
            upper = Q3 + threshold * IQR

            # Application du clipping pour neutraliser les outliers
            df_clean[col] = df_clean[col].clip(lower, upper)

    return df_clean

def  split_and_scale(df: pd.DataFrame, config: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, StandardScaler]:
    """
        Sépare les données en train/test et applique un scaling standard.
        Returns:
            X_train, X_test, y_train, y_test, scaler
    """
    target_column = config['data']['target_column']
    scale_features = config['preprocessing']['scale_features']
    test_size = config['data']['test_size']
    random_seed = config['project']['random_seed']

    # Séparation features / target
    X = df.drop(columns=[target_column])
    y = df[target_column].values

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_seed
    )

    scaler = None

    # Scaling (fit UNIQUEMENT sur le train)
    if scale_features:
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)
    else:
        X_train = X_train.values
        X_test = X_test.values

    return X_train, X_test, y_train, y_test, scaler
