import pandas as pd

def encode_categorical(df, columns):
    """Encode categorical columns."""
    return pd.get_dummies(df, columns=columns, drop_first=True)

def clean_missing_values(df, numeric_cols, categorical_cols):
    """Handle missing values in the dataset."""
    for col in numeric_cols:
        df[col] = df[col].fillna(df[col].mean())
    for col in categorical_cols:
        df[col] = df[col].fillna('Unknown')
    return df