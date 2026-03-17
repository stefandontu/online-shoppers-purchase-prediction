"""
preprocessing.py — Data Preprocessing

Handles label encoding of categorical variables and optional
feature scaling (MinMax, Standard, or Robust).
"""

import pandas as pd
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, StandardScaler, RobustScaler


NUMERIC_FEATURES = [
    'Administrative', 'Administrative_Duration',
    'Informational', 'Informational_Duration',
    'ProductRelated', 'ProductRelated_Duration',
    'BounceRates', 'ExitRates', 'PageValues',
]


def encode_labels(data: pd.DataFrame, target: pd.Series):
    """
    Label-encode categorical columns (Month, VisitorType, Weekend)
    and the target Series (Revenue).

    Returns:
        data (pd.DataFrame): encoded feature DataFrame
        target (array-like):  encoded target array
    """
    le = LabelEncoder()

    le.fit(['Jan', 'Feb', 'Mar', 'Apr', 'May', 'June',
            'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'])
    data = data.copy()
    data['Month'] = le.transform(data['Month'])

    le.fit(['Returning_Visitor', 'New_Visitor', 'Other'])
    data['VisitorType'] = le.transform(data['VisitorType'])

    le.fit(['False', 'True'])
    data['Weekend'] = le.transform(data['Weekend'])

    target_encoded = le.transform(target.astype(str))

    return data, target_encoded


def scale_features(data: pd.DataFrame, scaler_type: str = 'none') -> pd.DataFrame:
    """
    Scale numeric feature columns using the specified scaler.

    Args:
        data:        encoded feature DataFrame
        scaler_type: one of 'none', 'minmax', 'standard', 'robust'

    Returns:
        data (pd.DataFrame): scaled feature DataFrame
    """
    if scaler_type == 'none':
        return data

    scalers = {
        'minmax': MinMaxScaler(),
        'standard': StandardScaler(),
        'robust': RobustScaler(),
    }

    if scaler_type not in scalers:
        raise ValueError(
            f"Unknown scaler '{scaler_type}'. Choose from: none, minmax, standard, robust"
        )

    scaler = scalers[scaler_type]
    data = data.copy()
    data[NUMERIC_FEATURES] = scaler.fit_transform(data[NUMERIC_FEATURES])
    print(f"Applied {scaler_type} scaling to numeric features.")
    return data
