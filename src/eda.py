import matplotlib.pyplot as plt
import seaborn as sns

from src.config import OUTPUT_DIR


def save_plot(filename):
    """Save the current matplotlib chart and close it."""
    output_path = OUTPUT_DIR / filename
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"Saved chart: {output_path}")


def remove_legend_if_present(ax):
    """Remove a chart legend only when Seaborn creates one."""
    legend = ax.get_legend()
    if legend is not None:
        legend.remove()


def run_eda(df):
    """Create simple visualizations to understand employee attrition patterns."""
    print("\nBasic dataset information:")
    df.info()

    print("\nSummary statistics:")
    print(df.describe())

    sns.set_theme(style="whitegrid")

    plt.figure(figsize=(6, 4))
    ax = sns.countplot(data=df, x="Attrition", hue="Attrition", palette="Set2")
    remove_legend_if_present(ax)
    plt.title("Employee Attrition Count")
    plt.xlabel("Attrition")
    plt.ylabel("Number of Employees")
    save_plot("attrition_count.png")

    plt.figure(figsize=(7, 4))
    sns.histplot(data=df, x="Age", hue="Attrition", bins=20, kde=True, palette="Set1")
    plt.title("Age Distribution by Attrition")
    plt.xlabel("Age")
    save_plot("age_distribution_by_attrition.png")

    plt.figure(figsize=(8, 4))
    ax = sns.boxplot(data=df, x="Attrition", y="MonthlyIncome", hue="Attrition", palette="Set3")
    remove_legend_if_present(ax)
    plt.title("Monthly Income by Attrition")
    plt.xlabel("Attrition")
    plt.ylabel("Monthly Income")
    save_plot("monthly_income_by_attrition.png")

    if "OverTime" in df.columns:
        plt.figure(figsize=(7, 4))
        sns.countplot(data=df, x="OverTime", hue="Attrition", palette="Set2")
        plt.title("OverTime vs Attrition")
        plt.xlabel("OverTime")
        plt.ylabel("Number of Employees")
        save_plot("overtime_vs_attrition.png")
