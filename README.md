# Intern Details

Intern ID: CITS1623
Full Name: JONNA ABHISHEK  
Duration: 4 Weeks

# Employee Attrition Prediction

An intermediate-level, internship-friendly Machine Learning project that predicts whether an employee is likely to leave the company using the IBM HR Analytics Employee Attrition dataset.

## Project Objective

Employee attrition is a common business problem where companies try to understand why employees leave and how to reduce turnover. This project builds a simple Random Forest classification model to predict employee attrition and identify the most important factors that influence it.

## Dataset

Dataset used: **IBM HR Analytics Employee Attrition & Performance**

Common file name:

```text
WA_Fn-UseC_-HR-Employee-Attrition.csv
```

You can download it from Kaggle:

```text
https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset
```

After downloading, place the CSV file here:

```text
employee_attrition_prediction/data/WA_Fn-UseC_-HR-Employee-Attrition.csv
```

## Project Structure

```text
employee_attrition_prediction/
├── data/
│   └── .gitkeep
├── outputs/
│   └── .gitkeep
├── src/
│   ├── config.py
│   ├── data_cleaning.py
│   ├── eda.py
│   ├── feature_selection.py
│   └── model_training.py
├── main.py
├── requirements.txt
└── README.md
```

## Workflow

1. Load the IBM HR Analytics dataset.
2. Clean the data by checking missing values and removing columns that do not help prediction.
3. Encode categorical columns using label encoding.
4. Perform exploratory data analysis with basic visualizations.
5. Select useful features and separate input features from the target variable.
6. Split the data into training and testing sets.
7. Train a Random Forest classifier.
8. Evaluate the model using Accuracy, Confusion Matrix, and Classification Report.
9. Display the top factors affecting employee attrition.

## Setup

Create a virtual environment:

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## How to Run

From the project folder, run:

```bash
python main.py
```

The script prints model results in the terminal and saves EDA charts in the `outputs/` folder.

## Expected Results

Random Forest usually gives good accuracy on this dataset because it can handle many numerical and encoded categorical features. Results may vary slightly depending on the train-test split.

The project reports:

- Accuracy score
- Confusion matrix
- Classification report with precision, recall, and F1-score
- Top factors affecting attrition based on Random Forest feature importance

Common important factors often include:

- OverTime
- MonthlyIncome
- Age
- TotalWorkingYears
- DistanceFromHome
- JobSatisfaction
- YearsAtCompany

## Notes

- This project keeps the workflow simple and easy to understand.
- Label encoding is used for categorical variables to keep the code beginner-friendly.
- Random Forest feature importance is used to identify the most influential attrition factors.
- The dataset file is not included in this repository. Download it separately and place it in the `data/` folder.
