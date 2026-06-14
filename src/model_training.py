import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

from src.config import OUTPUT_DIR, RANDOM_STATE, TEST_SIZE


def train_random_forest(x, y):
    """Split the data and train a Random Forest classifier."""
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=RANDOM_STATE,
        class_weight="balanced",
    )

    model.fit(x_train, y_train)
    print("\nRandom Forest model trained successfully.")

    return model, x_train, x_test, y_train, y_test


def evaluate_model(model, x_test, y_test):
    """Evaluate the model using common classification metrics."""
    y_pred = model.predict(x_test)

    accuracy = accuracy_score(y_test, y_pred)
    matrix = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred)

    print("\nModel Evaluation")
    print("-" * 45)
    print(f"Accuracy: {accuracy:.4f}")

    print("\nConfusion Matrix:")
    print(matrix)

    print("\nClassification Report:")
    print(report)


def show_top_features(model, feature_names, top_n=10):
    """Display the most important factors affecting employee attrition."""
    importance_df = pd.DataFrame(
        {
            "Feature": feature_names,
            "Importance": model.feature_importances_,
        }
    ).sort_values(by="Importance", ascending=False)

    print(f"\nTop {top_n} Factors Affecting Employee Attrition")
    print("-" * 45)
    print(importance_df.head(top_n).to_string(index=False))

    importance_path = OUTPUT_DIR / "feature_importance.csv"
    importance_df.to_csv(importance_path, index=False)

    plt.figure(figsize=(9, 5))
    ax = sns.barplot(
        data=importance_df.head(top_n),
        x="Importance",
        y="Feature",
        hue="Feature",
        palette="viridis",
    )
    legend = ax.get_legend()
    if legend is not None:
        legend.remove()
    plt.title(f"Top {top_n} Employee Attrition Factors")
    plt.xlabel("Feature Importance")
    plt.ylabel("Feature")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "top_attrition_factors.png", dpi=150)
    plt.close()

    print(f"\nSaved feature importance table: {importance_path}")
    print(f"Saved feature importance chart: {OUTPUT_DIR / 'top_attrition_factors.png'}")

    return importance_df
