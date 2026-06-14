from src.config import DATA_PATH
from src.data_cleaning import clean_data, encode_categorical_columns, load_data
from src.eda import run_eda
from src.feature_selection import prepare_features
from src.model_training import evaluate_model, show_top_features, train_random_forest


def main():
    """Run the complete employee attrition prediction workflow."""
    print("Employee Attrition Prediction Project")
    print("-" * 45)

    try:
        df = load_data(DATA_PATH)
    except FileNotFoundError as error:
        print(f"\n{error}")
        return

    df = clean_data(df)

    run_eda(df)

    encoded_df, encoders = encode_categorical_columns(df)
    x, y = prepare_features(encoded_df)

    model, x_train, x_test, y_train, y_test = train_random_forest(x, y)

    evaluate_model(model, x_test, y_test)
    show_top_features(model, x.columns)

    print("\nEDA charts saved in the outputs folder.")
    print(f"Encoded categorical columns: {', '.join(encoders.keys())}")


if __name__ == "__main__":
    main()
