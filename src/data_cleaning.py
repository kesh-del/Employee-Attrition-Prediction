import pandas as pd
from sklearn.preprocessing import LabelEncoder


def load_data(data_path):
    """Load the employee attrition CSV file."""
    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {data_path}. "
            "Download the IBM HR Analytics dataset and place the CSV in the data folder."
        )

    df = pd.read_csv(data_path)
    print(f"Dataset loaded successfully. Shape: {df.shape}")
    return df


def clean_data(df):
    """Clean the dataset by removing duplicates and unhelpful constant columns."""
    df = df.copy()

    print("\nMissing values per column:")
    print(df.isnull().sum())

    duplicate_count = df.duplicated().sum()
    if duplicate_count > 0:
        df = df.drop_duplicates()
        print(f"\nRemoved {duplicate_count} duplicate rows.")
    else:
        print("\nNo duplicate rows found.")

    columns_to_drop = [
        "EmployeeCount",
        "EmployeeNumber",
        "Over18",
        "StandardHours",
    ]

    existing_columns = [column for column in columns_to_drop if column in df.columns]
    df = df.drop(columns=existing_columns)

    if existing_columns:
        print(f"Dropped unhelpful columns: {existing_columns}")

    return df


def encode_categorical_columns(df):
    """Encode text columns into numeric values using LabelEncoder."""
    df = df.copy()
    encoders = {}

    categorical_columns = df.select_dtypes(include=["object"]).columns

    for column in categorical_columns:
        encoder = LabelEncoder()
        df[column] = encoder.fit_transform(df[column])
        encoders[column] = encoder

    print(f"\nEncoded categorical columns: {list(categorical_columns)}")
    return df, encoders
