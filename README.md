# Automated ML Pipeline

A Streamlit-based application that automates the end-to-end machine learning workflow. It accepts raw data and processes it through profiling, cleaning, feature engineering, model training, explainability, predictions, and reporting.

Repository: [https://github.com/Abdelrahman-0-20/Automated-Pipeline-](https://github.com/Abdelrahman-0-20/Automated-Pipeline-)

---

## Overview

The table below summarizes the main components of the platform and what each part is responsible for.

| Component | Purpose |
|-----------|---------|
| Data Upload | Load datasets from files or built-in examples |
| Data Quality | Detect missing values, duplicates, constant columns, and other issues |
| Data Cleaning | Apply recommended fixes such as imputation, outlier handling, and duplicate removal |
| EDA | Explore data using interactive charts and statistics |
| Feature Engineering | Create new features and encode existing ones |
| ML Pipeline | Train and compare multiple machine learning models |
| Hyperparameter Tuning | Provide a framework for GridSearchCV, RandomizedSearchCV, and Optuna |
| Explainability | Interpret models using SHAP, permutation importance, and feature importance |
| Predictions | Generate single and batch predictions |
| Business Intelligence | Produce automated insights, recommendations, and questions |
| Reports | Export results in HTML, Excel, and JSON formats |

The application is designed to reduce manual work in data science projects. Each component can be used independently, but the full workflow is most effective when the steps are followed in order.

---

## Features

The table below lists the primary features and their descriptions.

| Feature | Description |
|---------|-------------|
| Multi-format data loading | Supports CSV, Excel, JSON, and Parquet files |
| Example datasets | Includes Customer Churn, Iris, Breast Cancer, Housing, and Wine |
| Data profiling | Detects column types, missing values, unique counts, and duplicates |
| Quality recommendations | Suggests actions for missing values, constant columns, ID columns, and skewness |
| Automated cleaning | Applies imputation, outlier handling, duplicate removal, and type fixes |
| Interactive EDA | Uses Plotly for histograms, boxplots, bar charts, correlation heatmaps, and target analysis |
| Feature engineering | Creates datetime, text, numerical, and categorical features |
| Feature selection | Uses variance threshold, correlation filtering, mutual information, and model-based selection |
| Model training | Trains and compares regression and classification models |
| Cross-validation | Evaluates models with K-Fold cross-validation |
| Model comparison | Ranks models by R2, F1, accuracy, precision, recall, and ROC-AUC |
| Explainability | Provides SHAP values, permutation importance, and feature importance |
| Single prediction | Allows manual input of feature values |
| Batch prediction | Accepts a CSV file and returns predictions for all rows |
| Business insights | Generates insights, recommendations, KPIs, and questions |
| Report generation | Exports reports in HTML, Excel, JSON, and PDF via HTML |

This platform is intended for analysts, data scientists, and machine learning engineers who want a faster way to prototype and evaluate models.

---

## Workflow

The table below explains the recommended workflow and the expected output at each step.

| Step | Page | Action | Output |
|------|------|--------|--------|
| 1 | Data Upload | Upload a file or load an example dataset | Loaded DataFrame |
| 2 | Data Quality | Review profiling and quality issues | List of issues and recommendations |
| 3 | Data Cleaning | Select and apply cleaning operations | Cleaned DataFrame |
| 4 | EDA | Explore distributions, correlations, and target behavior | Charts and statistics |
| 5 | Feature Engineering | Create and select features | Engineered DataFrame |
| 6 | ML Pipeline | Train and compare models | Model results and metrics |
| 7 | Hyperparameter Tuning | Review tuning framework or add custom tuning | Optimized parameters |
| 8 | Explainability | Interpret the best model | Feature importance and SHAP values |
| 9 | Predictions | Make single or batch predictions | Prediction results |
| 10 | Business Intelligence | Generate insights and recommendations | Business analysis |
| 11 | Reports | Export the analysis | HTML, Excel, JSON, or PDF |

Following this order helps maintain consistency and avoids data leakage or missing preprocessing steps.

---

## Supported Input Formats

| Format | Extension | Notes |
|--------|-----------|-------|
| CSV | .csv | Most common tabular format |
| Excel | .xlsx, .xls | Supports multiple sheets depending on file |
| JSON | .json | Accepts arrays or objects |
| Parquet | .parquet | Efficient columnar storage |

The loader functions handle common parsing errors and display an error message if a file cannot be read.

---

## Data Quality Analysis

| Check | Description | Suggested Action |
|-------|-------------|------------------|
| Missing values | Calculates missing count and percentage per column | Impute, exclude, or review |
| Duplicate rows | Counts exact duplicate records | Remove duplicates |
| Constant columns | Detects columns with a single unique value | Exclude from modeling |
| Near-constant columns | Detects columns where one value dominates | Exclude or review |
| High cardinality | Detects categorical columns with many unique values | Use target encoding or review |
| ID columns | Detects identifier-like columns | Exclude from features |
| Impossible values | Detects negative age or extreme values | Replace or cap |
| Skewness | Detects highly skewed numerical columns | Apply log transformation |

The quality analysis produces issues with severity levels: critical, warning, and info. Each issue includes a recommendation and a suggested action.

---

## Data Cleaning Methods

| Method | Type | Description |
|--------|------|-------------|
| Mean imputation | Numerical | Fills missing values with the column mean |
| Median imputation | Numerical | Fills missing values with the column median |
| Mode imputation | Categorical | Fills missing values with the most frequent value |
| Constant imputation | Categorical | Fills missing values with a fixed label |
| KNN imputation | Numerical | Uses nearest neighbors to estimate missing values |
| Iterative imputation | Numerical | Uses multivariate imputation by chained equations |
| IQR outlier removal | Numerical | Removes values outside 1.5 times the interquartile range |
| Outlier capping | Numerical | Clips values to the IQR bounds |
| Winsorization | Numerical | Clips values to the 1st and 99th percentiles |
| Duplicate removal | Dataset | Removes exact duplicate rows |

Cleaning operations can be selected manually or applied automatically based on the quality report.

---

## Feature Engineering

| Category | Techniques | Description |
|----------|------------|-------------|
| Datetime | Year, month, day, hour, week, quarter, day of year, weekend flag | Extracts time-based signals |
| Text | Character count, word count, average word length | Converts text into numerical features |
| Numerical | Log transformation, polynomial features, interactions, ratios | Handles skewness and creates relationships |
| Categorical | One-hot encoding, ordinal encoding, target encoding, frequency encoding | Converts categories into model-ready values |
| Feature selection | Variance threshold, correlation filtering, mutual information, model-based selection | Removes irrelevant or redundant features |

Feature engineering is optional but recommended for improving model performance.

---

## Machine Learning Models

The table below lists the supported models for each problem type. XGBoost, LightGBM, and CatBoost are used if the corresponding libraries are installed.

| Problem Type | Models |
|--------------|--------|
| Regression | Linear Regression, Ridge, Lasso, ElasticNet, Decision Tree, Random Forest, Extra Trees, Gradient Boosting, HistGradientBoosting, XGBoost, LightGBM, CatBoost |
| Classification | Logistic Regression, KNN, Decision Tree, Random Forest, Extra Trees, Gradient Boosting, SVM, HistGradientBoosting, XGBoost, LightGBM, CatBoost |

The platform trains each model, evaluates it on a test set, and performs cross-validation. The best model is selected based on R2 for regression and F1 for classification.

---

## Evaluation Metrics

| Problem Type | Metrics | Purpose |
|--------------|---------|---------|
| Regression | MAE, RMSE, R2, CV R2 | Measure prediction error and explained variance |
| Classification | Accuracy, Precision, Recall, F1, ROC-AUC, CV F1 | Measure classification quality and class separation |

The metrics are displayed in comparison tables and can be exported in reports.

---

## Model Explainability

| Method | Purpose | Output |
|--------|---------|--------|
| Feature Importance | Shows which features the model uses most | Bar chart and table |
| Permutation Importance | Measures the impact of shuffling each feature | Bar chart and table |
| SHAP Values | Explains the direction and magnitude of feature impact | Summary ranking and values |
| SHAP Summary Plot | Visualizes feature impact across samples | Global explanation |

Explainability helps users understand why a model makes specific predictions and supports trust in the results.

---

## Predictions

| Mode | Input | Output |
|------|-------|--------|
| Single Prediction | Manual feature values | Predicted value or class, probability, risk category |
| Batch Prediction | CSV file with new data | Predictions for all rows, downloadable CSV |

The prediction interface handles missing values and validates input against the trained feature set.

---

## Business Intelligence

| Output | Description |
|--------|-------------|
| Insights | Key findings with statistical evidence and priority |
| Recommendations | Actionable suggestions with impact, effort, and category |
| KPIs | Key performance indicators with status and trend |
| Questions | Important questions discovered from the data |

Business intelligence is generated from the dataset and model results. It is intended to support decision-making and further investigation.

---

## Reports

| Format | Contents | Use Case |
|--------|----------|----------|
| HTML | Styled report with data overview, quality issues, column statistics, model results, insights, and recommendations | Sharing in a browser |
| Excel | Multi-sheet workbook with separate sheets for overview, columns, models, issues, insights, and recommendations | Further analysis in spreadsheets |
| JSON | Machine-readable report data | Integration with other tools |
| PDF | Generated by printing the HTML report from a browser | Printable documentation |

Reports can be customized by selecting which sections to include.

---

## Tech Stack

| Layer | Tools | Purpose |
|-------|-------|---------|
| Frontend | Streamlit | Interactive web application |
| Data Processing | Pandas, NumPy | Data manipulation and numerical operations |
| Machine Learning | Scikit-learn, XGBoost, LightGBM, CatBoost | Model training and evaluation |
| Visualization | Plotly, Seaborn | Interactive and statistical charts |
| Explainability | SHAP | Model interpretation |
| Reporting | OpenPyXL, JSON | Excel and JSON exports |

The optional libraries are used when available. If they are not installed, the platform falls back to scikit-learn models.

---

## Project Structure

| File | Description |
|------|-------------|
| app.py | Main Streamlit application |
| requirements.txt | Python dependencies |
| README.md | Project documentation |

---

## Installation

1. Clone the repository:

```bash
git clone https://github.com/Abdelrahman-0-20/Automated-Pipeline-.git
cd Automated-Pipeline-
