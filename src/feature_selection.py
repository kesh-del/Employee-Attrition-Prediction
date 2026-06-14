from src.config import TARGET_COLUMN


def prepare_features(df):
    """Separate input features and target variable."""
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Target column '{TARGET_COLUMN}' is missing from the dataset.")

    x = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]

    print(f"\nSelected {x.shape[1]} features for model training.")
    print(f"Target column: {TARGET_COLUMN}")

    return x, y
