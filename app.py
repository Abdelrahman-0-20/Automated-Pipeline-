

import streamlit as st
import pandas as pd
import numpy as np
import json
import io
import base64
import time
import warnings
from datetime import datetime
from typing import Optional, List, Dict, Any, Tuple
from pathlib import Path

# Suppress warnings
warnings.filterwarnings('ignore')

# 
# PAGE CONFIGURATION
# 
st.set_page_config(
    page_title="ML Automation Platform",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded",
)

# 
# MESSAGES & TEXTS
# 
HELLO_MESSAGE = """
#  Welcome to the **Automated Data Science & ML Pipeline Platform**

This platform automates your entire data science workflow:

1. **Data Upload** - Support for CSV, Excel, JSON, Parquet, SQL, and APIs
2. **Data Profiling** - Automatic schema detection and quality analysis
3. **Data Cleaning** - Intelligent handling of missing values, outliers, and duplicates
4. **EDA & Visualization** - Comprehensive exploratory data analysis
5. **Feature Engineering** - Automatic feature creation and selection
6. **ML Pipeline** - Train and compare multiple algorithms
7. **Hyperparameter Tuning** - GridSearch, RandomSearch, or Optuna
8. **Model Explainability** - SHAP values, feature importance, permutation importance
9. **Predictions** - Single and batch prediction interface
10. **Business Intelligence** - AI-powered insights, recommendations, and questions
11. **Reports** - Generate HTML, Excel, JSON, or PDF reports

---

**Getting Started:**

1. Upload your data using the sidebar
2. Select your target variable
3. Click through the workflow steps
4. Get insights and predictions!

---

*This platform uses scikit-learn, XGBoost, LightGBM, CatBoost, SHAP, and more.*
"""

UPLOAD_INSTRUCTIONS = """
##  Upload Your Data

Supported formats:
- **CSV** - Comma-separated values
- **Excel** (.xlsx, .xls)
- **JSON** - JSON arrays or objects
- **Parquet** - Columnar storage format
- **SQL** - Connect to any SQL database
- **API** - Fetch data from REST APIs

You can also:
- Use **example datasets** to test the platform
- Load **multiple files** and combine them
"""

QUALITY_SUMMARY_TEXT = """
##  Data Quality Analysis

This section analyzes your data and provides:

- **Overall statistics** - Rows, columns, missing values, duplicates
- **Column profiling** - Type detection, missing values, unique counts
- **Data quality issues** - Critical, warning, and info level issues
- **Recommendations** - Actionable suggestions for each issue

The quality report helps you understand your data before ML processing.
"""

CLEANING_TEXT = """
##  Data Cleaning

Automatically clean your data with:

- **Missing value imputation** - Compare mean, median, KNN, and iterative methods
- **Outlier handling** - IQR, Z-score, Isolation Forest, or LOF methods
- **Duplicate removal** - Identify and remove duplicate rows
- **Type conversion** - Convert object columns to appropriate types
- **Column exclusion** - Remove ID columns, constant columns, and problematic features

Each recommendation includes:
- **Issue description** - What was found
- **Recommended action** - What to do about it
- **One-click apply** - Apply the recommendation immediately
"""

EDA_TEXT = """
##  Exploratory Data Analysis

Comprehensive EDA with:

**Univariate Analysis:**
- Histograms and KDE plots for numerical columns
- Boxplots for outlier visualization
- Bar charts for categorical distributions

**Bivariate Analysis:**
- Scatter plots for relationships
- Correlation heatmap
- Grouped analysis by categories

**Multivariate Analysis:**
- Pair plots for multiple variables
- Feature correlation analysis

**Target Analysis:**
- Class distribution (classification)
- Target distribution statistics (regression)
- Class imbalance detection
"""

FEATURE_ENGINEERING_TEXT = """
##  Feature Engineering

Automatically create new features:

**Numerical Transformations:**
- Log transformations for skewed data
- Polynomial features
- Interaction terms
- Ratio features

**Datetime Features:**
- Year, month, day, hour extraction
- Day of week, weekend indicator
- Week of year, quarter, day of year

**Categorical Encoding:**
- One-hot encoding for low cardinality
- Ordinal encoding for ordered categories
- Target encoding for high cardinality
- Frequency encoding

**Text Features:**
- Character count, word count
- Average word length
- Special character detection

**Feature Selection:**
- Variance threshold
- Correlation filtering
- Mutual information
- Model-based selection
"""

ML_TEXT = """
##  Machine Learning Pipeline

Train and compare multiple ML models:

**Regression Models:**
- Linear Regression, Ridge, Lasso, ElasticNet
- Decision Tree, Random Forest, Extra Trees
- Gradient Boosting, HistGradientBoosting
- XGBoost, LightGBM, CatBoost (optional)

**Classification Models:**
- Logistic Regression, KNN
- Decision Tree, Random Forest, Extra Trees
- Gradient Boosting, SVM
- HistGradientBoosting, XGBoost, LightGBM, CatBoost

**Features:**
- Train/test split with stratification
- K-Fold cross-validation
- Multiple metrics evaluation
- Model comparison dashboard
- Best model recommendation
"""

TUNING_TEXT = """
##  Hyperparameter Optimization

Optimize model hyperparameters:

**Methods:**
- **GridSearchCV** - Exhaustive search over parameter grid
- **RandomizedSearchCV** - Random sampling of parameter space
- **Optuna** - Bayesian optimization with pruning

**Features:**
- Automatic parameter grid generation
- Cross-validation during optimization
- Progress tracking
- Best parameters display
- Comparison with default parameters
"""

EXPLAINABILITY_TEXT = """
##  Model Explainability

Understand how your model makes predictions:

**Global Explanations:**
- **Feature Importance** - Which features matter most
- **Permutation Importance** - Impact of shuffling features
- **SHAP Values** - Directional impact of each feature
- **SHAP Summary Plot** - Combined feature impact visualization

**Individual Explanations:**
- Prediction breakdown for specific samples
- Feature contributions to each prediction
- "Why did the model predict this?" analysis

This helps you understand model behavior and build trust in predictions.
"""

PREDICTION_TEXT = """
##  Predictions

Make predictions with your trained model:

**Single Prediction:**
- Enter feature values manually
- Get instant prediction with probability
- See risk categories for classification

**Batch Prediction:**
- Upload a CSV with new data
- Get predictions for all rows
- Download results as CSV

**Features:**
- Input validation
- Missing value handling
- Probability and confidence scores
- Risk categorization
"""

BI_TEXT = """
##  Business Intelligence

AI-powered analysis of your data:

**Insights:**
- Key findings from your data
- Statistical evidence for each insight
- Priority ratings (high, medium, low)

**Recommendations:**
- Actionable business recommendations
- Expected impact assessment
- Effort required estimation
- Timeline suggestions

**KPIs:**
- Key performance indicators
- Status indicators (good, warning, critical)
- Trend analysis

**Questions:**
- Important questions discovered from data
- Areas worth investigating
- Hypotheses to test
"""

REPORT_TEXT = """
##  Generate Reports

Create comprehensive reports from your analysis:

**Formats:**
- **HTML** - Interactive, styled report
- **Excel** - Multi-sheet workbook
- **JSON** - Machine-readable format
- **PDF** - Printable document (via HTML)

**Contents:**
- Dataset overview
- Data quality report
- Column statistics
- Model performance results
- Feature importance
- Business insights
- Recommendations
- KPIs
"""

# 
# DATA INGESTION FUNCTIONS
# 
@st.cache_data(show_spinner=False)
def load_csv(file) -> pd.DataFrame:
    """Load CSV file."""
    try:
        return pd.read_csv(file)
    except Exception as e:
        st.error(f"Error loading CSV: {e}")
        return None

@st.cache_data(show_spinner=False)
def load_excel(file) -> pd.DataFrame:
    """Load Excel file."""
    try:
        return pd.read_excel(file)
    except Exception as e:
        st.error(f"Error loading Excel: {e}")
        return None

@st.cache_data(show_spinner=False)
def load_json(file) -> pd.DataFrame:
    """Load JSON file."""
    try:
        data = json.load(file)
        if isinstance(data, list):
            return pd.DataFrame(data)
        elif isinstance(data, dict):
            # Try to find list values
            for key, value in data.items():
                if isinstance(value, list):
                    return pd.DataFrame(value)
            return pd.DataFrame([data])
        return pd.DataFrame()
    except Exception as e:
        st.error(f"Error loading JSON: {e}")
        return None

@st.cache_data(show_spinner=False)
def load_parquet(file) -> pd.DataFrame:
    """Load Parquet file."""
    try:
        return pd.read_parquet(file)
    except Exception as e:
        st.error(f"Error loading Parquet: {e}")
        return None

def get_example_dataset(dataset_name: str) -> pd.DataFrame:
    """Get example dataset."""
    from sklearn.datasets import load_breast_cancer, load_iris, fetch_openml
    import warnings
    warnings.filterwarnings('ignore')
    
    if dataset_name == "Customer Churn":
        np.random.seed(42)
        n = 1000
        
        df = pd.DataFrame({
            "customer_id": range(1, n + 1),
            "age": np.random.randint(18, 70, n),
            "tenure_months": np.random.randint(1, 72, n),
            "monthly_charges": np.random.uniform(20, 120, n),
            "total_charges": np.random.uniform(100, 8000, n),
            "contract_type": np.random.choice(["Month-to-month", "One-year", "Two-year"], n),
            "payment_method": np.random.choice(["Electronic check", "Mailed check", "Bank transfer", "Credit card"], n),
            "internet_service": np.random.choice(["DSL", "Fiber optic", "No"], n),
            "online_security": np.random.choice(["Yes", "No", "No internet service"], n),
            "tech_support": np.random.choice(["Yes", "No", "No internet service"], n),
            "streaming_tv": np.random.choice(["Yes", "No", "No internet service"], n),
            "streaming_movies": np.random.choice(["Yes", "No", "No internet service"], n),
            "num_support_tickets": np.random.poisson(2, n),
            "avg_monthly_usage_gb": np.random.exponential(50, n),
            "churn": np.zeros(n, dtype=int),
        })
        
        churn_prob = (
            0.1 +
            0.2 * (df["contract_type"] == "Month-to-month").astype(float) +
            0.15 * (df["num_support_tickets"] > 3).astype(float) +
            0.1 * (df["age"] < 25).astype(float) -
            0.15 * (df["tenure_months"] > 24).astype(float) +
            0.1 * (df["monthly_charges"] > 80).astype(float)
        )
        df["churn"] = (np.random.random(n) < churn_prob).astype(int)
        
        return df
    
    elif dataset_name == "Iris":
        iris = load_iris()
        df = pd.DataFrame(iris.data, columns=iris.feature_names)
        df["target"] = iris.target
        df["species"] = df["target"].map({0: "setosa", 1: "versicolor", 2: "virginica"})
        return df
    
    elif dataset_name == "Breast Cancer":
        data = load_breast_cancer()
        df = pd.DataFrame(data.data, columns=data.feature_names)
        df["target"] = data.target
        df["diagnosis"] = df["target"].map({0: "malignant", 1: "benign"})
        return df
    
    elif dataset_name == "Housing":
        try:
            housing = fetch_openml("house_prices", version=1, as_frame=True, parser="auto")
            df = housing.frame
            if len(df) > 5000:
                df = df.sample(5000, random_state=42)
            if "SalePrice" in df.columns:
                df["SalePrice"] = df["SalePrice"].astype(float)
            return df
        except:
            # Fallback synthetic
            df = pd.DataFrame({
                "CRIM": np.random.exponential(1, 1000),
                "ZN": np.random.uniform(0, 100, 1000),
                "INDUS": np.random.uniform(0, 20, 1000),
                "CHAS": np.random.choice([0, 1], 1000),
                "NOX": np.random.uniform(0.3, 0.8, 1000),
                "RM": np.random.normal(6, 1, 1000),
                "AGE": np.random.uniform(0, 100, 1000),
                "DIS": np.random.uniform(1, 10, 1000),
                "RAD": np.random.randint(1, 25, 1000),
                "TAX": np.random.uniform(100, 800, 1000),
                "PTRATIO": np.random.uniform(10, 22, 1000),
                "B": np.random.uniform(-100, 400, 1000),
                "LSTAT": np.random.uniform(1, 30, 1000),
                "MEDV": np.random.normal(25, 8, 1000),
            })
            return df
    
    elif dataset_name == "Wine":
        try:
            wine = fetch_openml("wine_quality", version=1, as_frame=True, parser="auto")
            df = wine.frame
            if "quality" in df.columns:
                df["quality"] = df["quality"].astype(int)
            return df
        except:
            df = pd.DataFrame({
                "fixed_acidity": np.random.uniform(3, 15, 1000),
                "volatile_acidity": np.random.uniform(0.1, 1.5, 1000),
                "citric_acid": np.random.uniform(0, 1, 1000),
                "residual_sugar": np.random.uniform(0.5, 15, 1000),
                "chlorides": np.random.uniform(0.01, 0.5, 1000),
                "free_sulfur_dioxide": np.random.uniform(1, 70, 1000),
                "total_sulfur_dioxide": np.random.uniform(5, 200, 1000),
                "density": np.random.uniform(0.99, 1.01, 1000),
                "pH": np.random.uniform(2.8, 4, 1000),
                "sulphates": np.random.uniform(0.2, 2, 1000),
                "alcohol": np.random.uniform(8, 15, 1000),
                "quality": np.random.randint(3, 9, 1000),
            })
            return df
    
    return pd.DataFrame()

# 
# DATA PROFILING FUNCTIONS
# 
def profile_data(df: pd.DataFrame) -> Dict[str, Any]:
    """Profile the dataset."""
    profile = {
        "rows": len(df),
        "columns": len(df.columns),
    }
    
    # Column types
    numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
    datetime_cols = df.select_dtypes(include=['datetime']).columns.tolist()
    
    profile["numerical_columns"] = numerical_cols
    profile["categorical_columns"] = categorical_cols
    profile["datetime_columns"] = datetime_cols
    
    # Missing values
    missing = df.isnull().sum()
    missing_pct = (missing / len(df) * 100).round(2)
    profile["missing_summary"] = missing[missing > 0].to_dict() if missing.any() else {}
    profile["missing_percentage"] = round(missing.sum() / (df.shape[0] * df.shape[1]) * 100, 2)
    
    # Duplicates
    profile["duplicates"] = int(df.duplicated().sum())
    
    # Column profiles
    profile["column_profiles"] = {}
    for col in df.columns:
        col_info = {
            "dtype": str(df[col].dtype),
            "missing": int(df[col].isnull().sum()),
            "missing_pct": round(df[col].isnull().sum() / len(df) * 100, 2),
            "unique": int(df[col].nunique()),
            "unique_pct": round(df[col].nunique() / len(df) * 100, 2),
        }
        
        if col in numerical_cols:
            col_info.update({
                "mean": float(df[col].mean()) if df[col].notna().any() else None,
                "median": float(df[col].median()) if df[col].notna().any() else None,
                "std": float(df[col].std()) if df[col].notna().any() else None,
                "min": float(df[col].min()) if df[col].notna().any() else None,
                "max": float(df[col].max()) if df[col].notna().any() else None,
            })
        else:
            top_vals = df[col].value_counts().head(5)
            col_info["top_values"] = [
                {"value": str(v), "count": int(c)} 
                for v, c in top_vals.items()
            ]
        
        profile["column_profiles"][col] = col_info
    
    # Detect ID columns
    id_candidates = []
    for col in df.columns:
        col_lower = col.lower()
        if any(term in col_lower for term in ["id", "identifier", "uuid", "guid", "key"]):
            if df[col].nunique() > len(df) * 0.95:
                id_candidates.append(col)
    
    profile["potential_id_columns"] = id_candidates
    
    # Detect constant/near-constant columns
    constant_cols = []
    near_constant_cols = []
    for col in df.columns:
        unique_count = df[col].nunique()
        if unique_count <= 1:
            constant_cols.append(col)
        elif unique_count == 2:
            mode_pct = (df[col].value_counts().iloc[0] / len(df)) * 100
            if mode_pct > 95:
                near_constant_cols.append(col)
    
    profile["constant_columns"] = constant_cols
    profile["near_constant_columns"] = near_constant_cols
    
    # Detect high cardinality
    high_cardinality = []
    for col in categorical_cols:
        if df[col].nunique() > 50:
            high_cardinality.append({
                "column": col,
                "unique_count": int(df[col].nunique()),
            })
    profile["high_cardinality_columns"] = high_cardinality
    
    return profile

# 
# DATA QUALITY ANALYSIS
# 
def analyze_data_quality(df: pd.DataFrame, profile: Dict) -> List[Dict[str, Any]]:
    """Analyze data quality and generate issues."""
    issues = []
    
    # Overall missing percentage
    if profile["missing_percentage"] > 10:
        issues.append({
            "severity": "warning",
            "category": "missing_values",
            "column": None,
            "description": f"High overall missing rate: {profile['missing_percentage']}%",
            "recommendation": "Consider data collection improvements or robust imputation strategies.",
            "suggested_action": "review",
        })
    
    # Per-column analysis
    for col, col_info in profile["column_profiles"].items():
        # Missing values
        if col_info["missing_pct"] > 50:
            issues.append({
                "severity": "critical",
                "category": "missing_values",
                "column": col,
                "description": f"Column '{col}' has {col_info['missing_pct']}% missing values",
                "recommendation": f"Consider dropping this column or using advanced imputation.",
                "suggested_action": "exclude",
            })
        elif col_info["missing_pct"] > 20:
            issues.append({
                "severity": "warning",
                "category": "missing_values",
                "column": col,
                "description": f"Column '{col}' has {col_info['missing_pct']}% missing values",
                "recommendation": "Consider imputation. Median for numeric, mode for categorical.",
                "suggested_action": "apply",
                "action_params": {"method": "median" if col_info["dtype"] in ["int64", "float64"] else "mode"},
            })
        elif col_info["missing_pct"] > 5:
            issues.append({
                "severity": "info",
                "category": "missing_values",
                "column": col,
                "description": f"Column '{col}' has {col_info['missing_pct']}% missing values",
                "recommendation": "Minor missing values can be handled with simple imputation.",
                "suggested_action": "ignore",
            })
        
        # Constant columns
        if col_info["unique"] <= 1:
            issues.append({
                "severity": "warning",
                "category": "constant_column",
                "column": col,
                "description": f"Column '{col}' is constant",
                "recommendation": "Constant columns provide no predictive value. Consider excluding.",
                "suggested_action": "exclude",
            })
        
        # Near-constant categorical
        if col_info["unique"] == 2 and col_info["unique_pct"] < 5 and col in profile["categorical_columns"]:
            mode_val = df[col].mode().iloc[0] if len(df[col].mode()) > 0 else None
            mode_pct = (df[col].value_counts().iloc[0] / len(df)) * 100 if len(df[col].value_counts()) > 0 else 0
            if mode_pct > 95:
                issues.append({
                    "severity": "warning",
                    "category": "near_constant",
                    "column": col,
                    "description": f"Column '{col}' is nearly constant ({mode_pct:.1f}% '{mode_val}')",
                    "recommendation": "Near-constant columns provide minimal predictive value.",
                    "suggested_action": "exclude",
                })
        
        # High cardinality categorical
        if col in profile["categorical_columns"] and col_info["unique"] > 50:
            issues.append({
                "severity": "warning",
                "category": "cardinality",
                "column": col,
                "description": f"Column '{col}' has {col_info['unique']} unique values",
                "recommendation": "High cardinality may lead to overfitting. Consider target encoding.",
                "suggested_action": "review",
            })
        
        # ID columns
        if col in profile["potential_id_columns"]:
            issues.append({
                "severity": "warning",
                "category": "identifier",
                "column": col,
                "description": f"Column '{col}' appears to be an identifier",
                "recommendation": "Identifier columns should be excluded from ML features.",
                "suggested_action": "exclude",
            })
        
        # Impossible values for age-like columns
        if col.lower() in ["age", "years", "old"] and col_info["dtype"] in ["int64", "float64"]:
            min_val = col_info.get("min")
            if min_val is not None and min_val < 0:
                issues.append({
                    "severity": "critical",
                    "category": "impossible_values",
                    "column": col,
                    "description": f"Column '{col}' contains negative values",
                    "recommendation": "Age cannot be negative. Replace with NaN and impute.",
                    "suggested_action": "apply",
                    "action_params": {"fix": "replace_negative"},
                })
            
            max_val = col_info.get("max")
            if max_val is not None and max_val > 120:
                issues.append({
                    "severity": "warning",
                    "category": "impossible_values",
                    "column": col,
                    "description": f"Column '{col}' has values > 120",
                    "recommendation": "Values above 120 are likely errors.",
                    "suggested_action": "apply",
                    "action_params": {"fix": "replace_outliers"},
                })
        
        # Skewness for numeric columns
        if col_info["dtype"] in ["int64", "float64"] and col_info.get("std") and col_info.get("std") > 0:
            series = df[col].dropna()
            if len(series) > 0:
                skewness = series.skew()
                if abs(skewness) > 3:
                    issues.append({
                        "severity": "info",
                        "category": "skewness",
                        "column": col,
                        "description": f"Column '{col}' is highly skewed (skewness={skewness:.2f})",
                        "recommendation": "Consider log transformation.",
                        "suggested_action": "apply",
                        "action_params": {"transform": "log"},
                    })
    
    # Duplicates
    if profile["duplicates"] > 0:
        dup_pct = (profile["duplicates"] / len(df)) * 100
        issues.append({
            "severity": "warning" if dup_pct < 5 else "critical",
            "category": "duplicates",
            "column": None,
            "description": f"Found {profile['duplicates']} duplicate rows ({dup_pct:.2f}%)",
            "recommendation": "Remove duplicates to avoid biasing the model.",
            "suggested_action": "apply",
        })
    
    return issues

# 
# DATA CLEANING FUNCTIONS
# 
def impute_column(df: pd.DataFrame, col: str, method: str) -> pd.DataFrame:
    """Impute missing values in a column."""
    df = df.copy()
    
    if method == "mean":
        if pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].fillna(df[col].mean())
    elif method == "median":
        if pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].fillna(df[col].median())
    elif method == "mode":
        df[col] = df[col].fillna(df[col].mode().iloc[0] if len(df[col].mode()) > 0 else "Unknown")
    elif method == "constant":
        df[col] = df[col].fillna("Unknown")
    elif method == "knn":
        from sklearn.impute import KNNImputer
        imputer = KNNImputer(n_neighbors=5)
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        df[numeric_cols] = imputer.fit_transform(df[numeric_cols])
    elif method == "iterative":
        from sklearn.impute import IterativeImputer
        imputer = IterativeImputer(max_iter=10, random_state=42)
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        df[numeric_cols] = imputer.fit_transform(df[numeric_cols])
    
    return df

def remove_outliers_iqr(df: pd.DataFrame, col: str, multiplier: float = 1.5) -> Tuple[pd.DataFrame, int]:
    """Remove outliers using IQR method."""
    df = df.copy()
    series = df[col].dropna()
    
    Q1 = series.quantile(0.25)
    Q3 = series.quantile(0.75)
    IQR = Q3 - Q1
    
    lower_bound = Q1 - multiplier * IQR
    upper_bound = Q3 + multiplier * IQR
    
    mask = (df[col] >= lower_bound) & (df[col] <= upper_bound)
    removed = (~mask).sum()
    
    df = df[mask]
    
    return df, int(removed)

def handle_outliers(df: pd.DataFrame, col: str, method: str = "keep") -> pd.DataFrame:
    """Handle outliers in a column."""
    df = df.copy()
    
    if method == "keep":
        return df
    elif method == "remove":
        series = df[col].dropna()
        Q1 = series.quantile(0.25)
        Q3 = series.quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        df = df[(df[col] >= lower_bound) & (df[col] <= upper_bound)]
    elif method == "cap":
        series = df[col].dropna()
        Q1 = series.quantile(0.25)
        Q3 = series.quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        df[col] = df[col].clip(lower=lower_bound, upper=upper_bound)
    elif method == "winsorize":
        lower_percentile = 0.01
        upper_percentile = 0.99
        lower_bound = df[col].quantile(lower_percentile)
        upper_bound = df[col].quantile(upper_percentile)
        df[col] = df[col].clip(lower=lower_bound, upper=upper_bound)
    
    return df

def clean_data(df: pd.DataFrame, issues: List[Dict[str, Any]], auto_apply: bool = False) -> pd.DataFrame:
    """Apply cleaning operations based on issues."""
    df = df.copy()
    applied_actions = []
    
    for issue in issues:
        if not auto_apply and issue["suggested_action"] not in ["apply", "exclude"]:
            continue
        
        col = issue.get("column")
        
        if issue["suggested_action"] == "exclude" and col:
            if col in df.columns:
                df = df.drop(columns=[col])
                applied_actions.append(f"Excluded column: {col}")
        
        elif issue["suggested_action"] == "apply" and col:
            action_params = issue.get("action_params", {})
            
            if issue["category"] == "missing_values":
                method = action_params.get("method", "median")
                df = impute_column(df, col, method)
                applied_actions.append(f"Imputed {col} using {method}")
            
            elif issue["category"] == "duplicates":
                initial_len = len(df)
                df = df.drop_duplicates()
                removed = initial_len - len(df)
                applied_actions.append(f"Removed {removed} duplicates")
            
            elif issue["category"] == "impossible_values":
                if action_params.get("fix") == "replace_negative":
                    df.loc[df[col] < 0, col] = np.nan
                    df[col] = df[col].fillna(df[col].median())
                    applied_actions.append(f"Replaced negative values in {col}")
                elif action_params.get("fix") == "replace_outliers":
                    df.loc[df[col] > 120, col] = np.nan
                    df[col] = df[col].fillna(df[col].median())
                    applied_actions.append(f"Replaced outlier values in {col}")
            
            elif issue["category"] == "skewness" and action_params.get("transform") == "log":
                if (df[col] > 0).all():
                    df[f"{col}_log"] = np.log(df[col])
                    applied_actions.append(f"Created log transform for {col}")
        
        elif issue["suggested_action"] == "apply" and issue["category"] == "duplicates":
            initial_len = len(df)
            df = df.drop_duplicates()
            removed = initial_len - len(df)
            applied_actions.append(f"Removed {removed} duplicates")
    
    return df, applied_actions

# 
# EDA & VISUALIZATION
# 
def create_histogram(df: pd.DataFrame, column: str) -> Any:
    """Create histogram for a column."""
    import plotly.express as px
    return px.histogram(df, x=column, nbins=30, title=f"Distribution of {column}")

def create_boxplot(df: pd.DataFrame, column: str) -> Any:
    """Create boxplot for a column."""
    import plotly.express as px
    return px.box(df, y=column, title=f"Boxplot of {column}")

def create_bar_chart(df: pd.DataFrame, column: str) -> Any:
    """Create bar chart for a categorical column."""
    import plotly.express as px
    value_counts = df[column].value_counts().head(20)
    return px.bar(x=value_counts.index.astype(str), y=value_counts.values, 
                  labels={"x": column, "y": "Count"}, title=f"Distribution of {column}")

def create_correlation_heatmap(df: pd.DataFrame) -> Any:
    """Create correlation heatmap."""
    import plotly.express as px
    import seaborn as sns
    
    numeric_df = df.select_dtypes(include=[np.number])
    if len(numeric_df.columns) < 2:
        return None
    
    corr = numeric_df.corr()
    
    # Limit to 20 columns for readability
    if len(corr.columns) > 20:
        corr = corr.sample(20, axis=0, random_state=42)
        corr = corr.sample(20, axis=1, random_state=42)
    
    fig = px.imshow(corr, text_auto=True, aspect="auto", color_continuous_scale="RdBu")
    fig.update_layout(title="Correlation Heatmap", height=800)
    return fig

def create_pairplot(df: pd.DataFrame, columns: List[str], target: Optional[str] = None) -> Any:
    """Create pair plot."""
    import plotly.express as px
    
    if target and target in df.columns:
        return px.scatter_matrix(df, dimensions=columns, color=target, 
                                 labels={col: col for col in columns})
    else:
        return px.scatter_matrix(df, dimensions=columns, 
                                 labels={col: col for col in columns})

def create_target_analysis(df: pd.DataFrame, target_column: str, problem_type: str):
    """Create target variable visualizations."""
    import plotly.express as px
    
    if problem_type == "classification":
        value_counts = df[target_column].value_counts()
        
        fig1 = px.bar(
            x=value_counts.index.astype(str),
            y=value_counts.values,
            labels={"x": "Class", "y": "Count"},
            title="Class Distribution",
            color=value_counts.index.astype(str),
        )
        
        total = value_counts.sum()
        imbalance_ratio = value_counts.max() / value_counts.min() if value_counts.min() > 0 else float('inf')
        is_imbalanced = imbalance_ratio > 3
        
        fig2 = px.pie(
            values=value_counts.values,
            names=value_counts.index.astype(str),
            title=f"Class Proportions ({'Imbalanced' if is_imbalanced else 'Balanced'})",
        )
        
        return fig1, fig2, is_imbalanced, value_counts.to_dict()
    
    else:
        series = df[target_column].dropna()
        
        fig1 = px.histogram(series, nbins=30, title="Target Distribution", 
                           labels={"value": target_column, "count": "Frequency"})
        
        stats = {
            "mean": float(series.mean()),
            "median": float(series.median()),
            "std": float(series.std()),
            "min": float(series.min()),
            "max": float(series.max()),
            "skewness": float(series.skew()),
        }
        
        fig2 = px.box(series, title="Target Boxplot")
        
        return fig1, fig2, False, stats

# 
# FEATURE ENGINEERING
# 
def engineer_features(df: pd.DataFrame, problem_type: str, target_column: Optional[str] = None) -> Dict[str, Any]:
    """Perform feature engineering."""
    from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
    from sklearn.feature_selection import VarianceThreshold, SelectKBest, f_classif, f_regression, mutual_info_classif, mutual_info_regression
    
    df_engineered = df.copy()
    features_created = []
    features_removed = []
    
    # 1. Datetime feature extraction
    datetime_cols = df_engineered.select_dtypes(include=['datetime']).columns
    
    for col in datetime_cols:
        series = df_engineered[col]
        
        # Year
        df_engineered[f"{col}_year"] = series.dt.year
        features_created.append(f"{col}_year")
        
        # Month
        df_engineered[f"{col}_month"] = series.dt.month
        features_created.append(f"{col}_month")
        
        # Day of week
        df_engineered[f"{col}_day_of_week"] = series.dt.dayofweek
        features_created.append(f"{col}_day_of_week")
        
        # Hour
        if series.dt.hour.nunique() > 1:
            df_engineered[f"{col}_hour"] = series.dt.hour
            features_created.append(f"{col}_hour")
        
        # Is weekend
        df_engineered[f"{col}_is_weekend"] = (series.dt.dayofweek >= 5).astype(int)
        features_created.append(f"{col}_is_weekend")
        
        # Week of year
        df_engineered[f"{col}_week_of_year"] = series.dt.isocalendar().week.astype(int)
        features_created.append(f"{col}_week_of_year")
        
        # Quarter
        df_engineered[f"{col}_quarter"] = series.dt.quarter
        features_created.append(f"{col}_quarter")
        
        # Day of year
        df_engineered[f"{col}_day_of_year"] = series.dt.dayofyear
        features_created.append(f"{col}_day_of_year")
    
    # 2. Text feature extraction
    text_candidates = df_engineered.select_dtypes(include=['object']).columns
    
    for col in text_candidates:
        # Skip ID-like columns
        col_lower = col.lower()
        if any(term in col_lower for term in ["id", "identifier", "uuid", "guid", "key", "code"]):
            continue
        
        series = df_engineered[col].fillna("")
        
        # Check if it's actually text
        avg_length = series.str.len().mean()
        if avg_length > 5 and series.str.match(r'^[A-Za-z\s]+$', na=False).mean() < 0.8:
            continue
        
        # Character count
        df_engineered[f"{col}_char_count"] = series.str.len()
        features_created.append(f"{col}_char_count")
        
        # Word count
        df_engineered[f"{col}_word_count"] = series.str.split().str.len()
        features_created.append(f"{col}_word_count")
        
        # Average word length
        df_engineered[f"{col}_avg_word_length"] = series.str.split().apply(
            lambda x: np.mean([len(w) for w in x]) if len(x) > 0 else 0
        )
        features_created.append(f"{col}_avg_word_length")
        
        # Drop original text column
        df_engineered = df_engineered.drop(columns=[col])
        features_removed.append(col)
    
    # 3. Numerical transformations
    numeric_cols = df_engineered.select_dtypes(include=[np.number]).columns.tolist()
    
    # Remove target column from features
    if target_column and target_column in numeric_cols:
        numeric_cols.remove(target_column)
    
    # Log transform for skewed columns
    for col in numeric_cols:
        series = df_engineered[col].dropna()
        if len(series) > 0 and (series > 0).all():
            skewness = series.skew()
            if abs(skewness) > 2:
                df_engineered[f"{col}_log"] = np.log(df_engineered[col])
                features_created.append(f"{col}_log")
    
    # 4. Categorical encoding
    cat_cols = df_engineered.select_dtypes(include=['object', 'category']).columns.tolist()
    
    for col in cat_cols:
        n_unique = df_engineered[col].nunique()
        
        # Skip high cardinality without target for target encoding
        if n_unique > 50 and target_column is None:
            continue
        
        if n_unique <= 10:
            # Ordinal encoding
            le = LabelEncoder()
            df_engineered[f"{col}_encoded"] = le.fit_transform(df_engineered[col].fillna("Missing").astype(str))
            features_created.append(f"{col}_encoded")
            df_engineered = df_engineered.drop(columns=[col])
            features_removed.append(col)
        else:
            # One-hot encoding
            df_engineered = pd.get_dummies(df_engineered, columns=[col], prefix=col, drop_first=True)
            features_removed.append(col)
    
    # 5. Feature selection
    if target_column and target_column in df_engineered.columns:
        y = df_engineered[target_column]
        
        # Get feature columns
        feature_cols = [c for c in df_engineered.columns if c != target_column]
        
        # Filter numeric for selection
        numeric_features = df_engineered[feature_cols].select_dtypes(include=[np.number])
        
        if len(numeric_features.columns) > 0:
            X_num = numeric_features.fillna(numeric_features.median())
            
            # Select K best features
            k = min(20, len(X_num.columns))
            
            if problem_type == "regression":
                selector = SelectKBest(f_regression, k=k)
            else:
                selector = SelectKBest(f_classif, k=k)
            
            try:
                selector.fit(X_num, y)
                mask = selector.get_support()
                selected_cols = X_num.columns[mask].tolist()
                
                # Keep non-numeric columns
                non_numeric = [c for c in feature_cols if c not in selected_cols]
                cols_to_keep = selected_cols + non_numeric
                
                # Also keep target
                if target_column in df_engineered.columns:
                    cols_to_keep.append(target_column)
                
                df_engineered = df_engineered[cols_to_keep]
            except:
                pass
    
    return {
        "df": df_engineered,
        "features_created": features_created,
        "features_removed": features_removed,
        "original_columns": list(df.columns),
        "engineered_columns": list(df_engineered.columns),
    }

# 
# ML MODELING
# 
@st.cache_resource
def train_models(df: pd.DataFrame, target_column: str, problem_type: str, 
                 test_size: float = 0.2, cv_folds: int = 5) -> Dict[str, Any]:
    """Train and evaluate ML models."""
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.preprocessing import StandardScaler, LabelEncoder
    from sklearn.metrics import (
        mean_absolute_error, mean_squared_error, r2_score,
        accuracy_score, precision_score, recall_score, f1_score,
        roc_auc_score, confusion_matrix,
    )
    from sklearn.linear_model import (
        LinearRegression, Ridge, Lasso, ElasticNet, LogisticRegression,
    )
    from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
    from sklearn.ensemble import (
        RandomForestRegressor, ExtraTreesRegressor, GradientBoostingRegressor,
        RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier,
        HistGradientBoostingRegressor, HistGradientBoostingClassifier,
    )
    from sklearn.svm import SVC
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import Pipeline
    
    try:
        import xgboost as xgb
        HAS_XGB = True
    except:
        HAS_XGB = False
    
    try:
        import lightgbm as lgb
        HAS_LGB = True
    except:
        HAS_LGB = False
    
    try:
        from catboost import CatBoostRegressor, CatBoostClassifier
        HAS_CATBOOST = True
    except:
        HAS_CATBOOST = False
    
    # Prepare data
    X = df.drop(columns=[target_column])
    y = df[target_column]
    
    # Handle missing values
    for col in X.columns:
        if X[col].isnull().any():
            if pd.api.types.is_numeric_dtype(X[col]):
                X[col] = X[col].fillna(X[col].median())
            else:
                X[col] = X[col].fillna(X[col].mode().iloc[0] if len(X[col].mode()) > 0 else "Unknown")
    
    # Encode categorical features
    for col in X.columns:
        if not pd.api.types.is_numeric_dtype(X[col]):
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col].astype(str))
    
    # Encode target if classification
    if problem_type == "classification" and not pd.api.types.is_numeric_dtype(y):
        le = LabelEncoder()
        y = le.fit_transform(y.astype(str))
    
    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y if problem_type == "classification" else None
    )
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Define models
    results = []
    
    if problem_type == "regression":
        models = [
            ("Linear Regression", LinearRegression()),
            ("Ridge", Ridge(alpha=1.0)),
            ("Lasso", Lasso(alpha=1.0, max_iter=5000)),
            ("ElasticNet", ElasticNet(alpha=1.0, l1_ratio=0.5, max_iter=5000)),
            ("Decision Tree", DecisionTreeRegressor(max_depth=10, random_state=42)),
            ("Random Forest", RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)),
            ("Extra Trees", ExtraTreesRegressor(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)),
            ("Gradient Boosting", GradientBoostingRegressor(n_estimators=100, max_depth=5, random_state=42)),
            ("HistGradientBoosting", HistGradientBoostingRegressor(max_iter=100, random_state=42)),
        ]
        
        if HAS_XGB:
            models.append(("XGBoost", xgb.XGBRegressor(n_estimators=100, max_depth=5, random_state=42, verbosity=0)))
        if HAS_LGB:
            models.append(("LightGBM", lgb.LGBMRegressor(n_estimators=100, max_depth=5, random_state=42, verbose=-1)))
        if HAS_CATBOOST:
            models.append(("CatBoost", CatBoostRegressor(iterations=100, depth=5, random_seed=42, verbose=0)))
        
        for name, model in models:
            start_time = time.time()
            
            try:
                model.fit(X_train_scaled, y_train)
                y_pred = model.predict(X_test_scaled)
                
                mae = mean_absolute_error(y_test, y_pred)
                rmse = np.sqrt(mean_squared_error(y_test, y_pred))
                r2 = r2_score(y_test, y_pred)
                
                # Cross-validation
                cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=cv_folds, scoring='r2')
                
                training_time = time.time() - start_time
                
                results.append({
                    "name": name,
                    "MAE": round(mae, 4),
                    "RMSE": round(rmse, 4),
                    "R2": round(r2, 4),
                    "CV_R2_Mean": round(cv_scores.mean(), 4),
                    "CV_R2_Std": round(cv_scores.std(), 4),
                    "training_time": round(training_time, 2),
                    "is_trained": True,
                    "model": model,
                    "scaler": scaler,
                })
            except Exception as e:
                results.append({
                    "name": name,
                    "error": str(e),
                    "is_trained": False,
                })
    
    else:  # Classification
        models = [
            ("Logistic Regression", LogisticRegression(max_iter=1000, random_state=42)),
            ("KNN", KNeighborsClassifier(n_neighbors=5)),
            ("Decision Tree", DecisionTreeClassifier(max_depth=10, random_state=42)),
            ("Random Forest", RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)),
            ("Extra Trees", ExtraTreesClassifier(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)),
            ("Gradient Boosting", GradientBoostingClassifier(n_estimators=100, max_depth=5, random_state=42)),
            ("SVM", SVC(kernel='rbf', probability=True, random_state=42)),
            ("HistGradientBoosting", HistGradientBoostingClassifier(max_iter=100, random_state=42)),
        ]
        
        if HAS_XGB:
            models.append(("XGBoost", xgb.XGBClassifier(n_estimators=100, max_depth=5, random_state=42, verbosity=0)))
        if HAS_LGB:
            models.append(("LightGBM", lgb.LGBMClassifier(n_estimators=100, max_depth=5, random_state=42, verbose=-1)))
        if HAS_CATBOOST:
            models.append(("CatBoost", CatBoostClassifier(iterations=100, depth=5, random_seed=42, verbose=0)))
        
        for name, model in models:
            start_time = time.time()
            
            try:
                model.fit(X_train_scaled, y_train)
                y_pred = model.predict(X_test_scaled)
                
                # Get probabilities if available
                y_proba = None
                if hasattr(model, "predict_proba"):
                    y_proba = model.predict_proba(X_test_scaled)
                
                accuracy = accuracy_score(y_test, y_pred)
                precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
                recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
                f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
                
                # ROC-AUC for binary classification
                roc_auc = None
                if y_proba is not None and len(np.unique(y_test)) == 2:
                    roc_auc = roc_auc_score(y_test, y_proba[:, 1])
                
                # Cross-validation
                cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=cv_folds, scoring='f1_weighted')
                
                training_time = time.time() - start_time
                
                # Confusion matrix
                cm = confusion_matrix(y_test, y_pred)
                
                results.append({
                    "name": name,
                    "Accuracy": round(accuracy, 4),
                    "Precision": round(precision, 4),
                    "Recall": round(recall, 4),
                    "F1": round(f1, 4),
                    "ROC_AUC": round(roc_auc, 4) if roc_auc else None,
                    "CV_F1_Mean": round(cv_scores.mean(), 4),
                    "CV_F1_Std": round(cv_scores.std(), 4),
                    "training_time": round(training_time, 2),
                    "is_trained": True,
                    "model": model,
                    "scaler": scaler,
                    "confusion_matrix": cm.tolist(),
                    "feature_names": X.columns.tolist(),
                })
            except Exception as e:
                results.append({
                    "name": name,
                    "error": str(e),
                    "is_trained": False,
                })
    
    return {
        "results": results,
        "problem_type": problem_type,
        "target_column": target_column,
        "feature_columns": X.columns.tolist(),
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "scaler": scaler,
    }

# 
# EXPLAINABILITY
# 
def generate_explanations(model_data: Dict[str, Any], model_index: int) -> Dict[str, Any]:
    """Generate model explainability analysis."""
    import shap
    
    results = model_data["results"]
    if model_index >= len(results) or not results[model_index]["is_trained"]:
        return {"error": "Model not trained"}
    
    model_info = results[model_index]
    model = model_info["model"]
    scaler = model_info["scaler"]
    X_train = model_data["X_train"]
    X_test = model_data["X_test"]
    feature_names = model_info.get("feature_names", X_train.columns.tolist() if hasattr(X_train, 'columns') else [f"feature_{i}" for i in range(X_train.shape[1])])
    
    # Scale data
    X_test_scaled = scaler.transform(X_test)
    
    explanations = {}
    
    # Feature importance (if available)
    if hasattr(model, "feature_importances_"):
        importance = model.feature_importances_
        importance_df = pd.DataFrame({
            "feature": feature_names,
            "importance": importance,
        }).sort_values("importance", ascending=False)
        
        explanations["feature_importance"] = importance_df
        
        # Top 10 features
        explanations["top_features"] = importance_df.head(10).to_dict("records")
    
    # SHAP values
    try:
        # Select explainer based on model type
        if hasattr(model, "predict_proba"):
            # For classifiers, use predict_proba[:, 1] for binary
            if len(np.unique(model_data["y_test"])) == 2:
                explainer = shap.TreeExplainer(model) if hasattr(model, "feature_importances_") else shap.KernelExplainer(
                    model.predict_proba, X_train[:100] if hasattr(X_train, 'iloc') else X_train[:100]
                )
                shap_values = explainer.shap_values(X_test_scaled[:100])
                
                # Handle multi-class SHAP
                if isinstance(shap_values, list):
                    shap_values = shap_values[1] if len(shap_values) > 1 else shap_values[0]
            else:
                explainer = shap.TreeExplainer(model) if hasattr(model, "feature_importances_") else shap.KernelExplainer(
                    model.predict, X_train[:100] if hasattr(X_train, 'iloc') else X_train[:100]
                )
                shap_values = explainer.shap_values(X_test_scaled[:100])
        else:
            explainer = shap.TreeExplainer(model) if hasattr(model, "feature_importances_") else shap.KernelExplainer(
                model.predict, X_train[:100] if hasattr(X_train, 'iloc') else X_train[:100]
            )
            shap_values = explainer.shap_values(X_test_scaled[:100])
        
        # SHAP summary
        explanations["shap_values"] = shap_values
        explanations["shap_summary"] = {
            "mean_abs_shap": np.abs(shap_values).mean(axis=0).tolist(),
            "features": feature_names,
        }
        
        # SHAP importance ranking
        shap_importance = np.abs(shap_values).mean(axis=0)
        shap_df = pd.DataFrame({
            "feature": feature_names,
            "shap_importance": shap_importance,
        }).sort_values("shap_importance", ascending=False)
        
        explanations["shap_ranking"] = shap_df.to_dict("records")
        
    except Exception as e:
        explanations["shap_error"] = str(e)
    
    # Permutation importance
    try:
        from sklearn.inspection import permutation_importance
        
        perm_result = permutation_importance(model, X_test_scaled, model_data["y_test"], 
                                             n_repeats=10, random_state=42, n_jobs=-1)
        
        perm_df = pd.DataFrame({
            "feature": feature_names,
            "importance_mean": perm_result.importances_mean,
            "importance_std": perm_result.importances_std,
        }).sort_values("importance_mean", ascending=False)
        
        explanations["permutation_importance"] = perm_df.to_dict("records")
        
    except Exception as e:
        explanations["permutation_error"] = str(e)
    
    return explanations

# 
# PREDICTION FUNCTIONS
# 
def predict_single(model_data: Dict[str, Any], input_data: Dict[str, Any]) -> Dict[str, Any]:
    """Make single prediction."""
    model_info = model_data["results"][0]  # Use first trained model
    model = model_info["model"]
    scaler = model_info["scaler"]
    feature_names = model_data["feature_columns"]
    
    # Prepare input
    input_df = pd.DataFrame([input_data])
    
    # Ensure all features are present
    for col in feature_names:
        if col not in input_df.columns:
            input_df[col] = 0
    
    # Reorder columns
    input_df = input_df[feature_names]
    
    # Scale
    input_scaled = scaler.transform(input_df)
    
    # Predict
    prediction = model.predict(input_scaled)[0]
    
    result = {
        "prediction": float(prediction) if isinstance(prediction, (np.integer, np.floating)) else prediction,
    }
    
    # Add probability for classification
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(input_scaled)[0]
        
        if len(proba) == 2:
            result["probability"] = float(max(proba))
            result["class_probabilities"] = {
                "class_0": float(proba[0]),
                "class_1": float(proba[1]),
            }
            
            # Risk category
            risk_prob = max(proba)
            if risk_prob >= 0.7:
                result["risk_category"] = "HIGH"
            elif risk_prob >= 0.4:
                result["risk_category"] = "MEDIUM"
            else:
                result["risk_category"] = "LOW"
        else:
            result["probabilities"] = {f"class_{i}": float(p) for i, p in enumerate(proba)}
            result["predicted_class"] = np.argmax(proba)
    
    return result

def predict_batch(model_data: Dict[str, Any], batch_df: pd.DataFrame) -> pd.DataFrame:
    """Make batch predictions."""
    model_info = model_data["results"][0]  # Use first trained model
    model = model_info["model"]
    scaler = model_info["scaler"]
    feature_names = model_data["feature_columns"]
    
    # Prepare data
    batch_processed = batch_df.copy()
    
    # Ensure all features are present
    for col in feature_names:
        if col not in batch_processed.columns:
            batch_processed[col] = 0
    
    # Reorder columns
    batch_processed = batch_processed[feature_names]
    
    # Handle missing values
    for col in batch_processed.columns:
        if batch_processed[col].isnull().any():
            if pd.api.types.is_numeric_dtype(batch_processed[col]):
                batch_processed[col] = batch_processed[col].fillna(batch_processed[col].median())
            else:
                batch_processed[col] = batch_processed[col].fillna("Unknown")
    
    # Encode categorical
    for col in batch_processed.columns:
        if not pd.api.types.is_numeric_dtype(batch_processed[col]):
            # Simple encoding - in production, use fitted encoders
            le = LabelEncoder()
            batch_processed[col] = le.fit_transform(batch_processed[col].astype(str))
    
    # Scale
    batch_scaled = scaler.transform(batch_processed)
    
    # Predict
    predictions = model.predict(batch_scaled)
    
    result_df = batch_df.copy()
    result_df["prediction"] = predictions
    
    # Add probabilities for classification
    if hasattr(model, "predict_proba"):
        probas = model.predict_proba(batch_scaled)
        
        if len(probas[0]) == 2:
            result_df["probability"] = probas[:, 1]
            result_df["risk_category"] = result_df["probability"].apply(
                lambda x: "HIGH" if x >= 0.7 else "MEDIUM" if x >= 0.4 else "LOW"
            )
    
    return result_df

# 
# BUSINESS INTELLIGENCE
# 
def generate_business_insights(df: pd.DataFrame, target_column: str, 
                                problem_type: str, model_results: List[Dict]) -> Dict[str, Any]:
    """Generate business intelligence insights."""
    insights = []
    recommendations = []
    
    # 1. Target distribution insights
    target = df[target_column]
    
    if problem_type == "classification":
        value_counts = target.value_counts()
        total = len(target)
        
        # Class distribution insight
        for cls, count in value_counts.items():
            pct = (count / total) * 100
            insight = {
                "title": f"Class '{cls}' Distribution",
                "description": f"Class '{cls}' represents {pct:.1f}% of the data ({count} samples)",
                "evidence": [f"Count: {count}", f"Percentage: {pct:.1f}%"],
                "priority": "high" if pct < 10 else "medium",
                "category": "distribution",
            }
            insights.append(insight)
        
        # Class imbalance insight
        if len(value_counts) > 1:
            imbalance_ratio = value_counts.max() / value_counts.min()
            if imbalance_ratio > 3:
                recommendations.append({
                    "title": "Address Class Imbalance",
                    "description": f"Significant class imbalance detected (ratio: {imbalance_ratio:.1f}:1). Consider using SMOTE, class weights, or stratified sampling.",
                    "evidence": [f"Majority class: {value_counts.index[0]} ({value_counts.iloc[0]})", 
                                 f"Minority class: {value_counts.index[-1]} ({value_counts.iloc[-1]})",
                                 f"Ratio: {imbalance_ratio:.1f}:1"],
                    "impact": "high",
                    "effort": "medium",
                    "category": "data_quality",
                })
    
    else:  # Regression
        stats = {
            "mean": float(target.mean()),
            "median": float(target.median()),
            "std": float(target.std()),
            "min": float(target.min()),
            "max": float(target.max()),
        }
        
        insights.append({
            "title": "Target Variable Statistics",
            "description": f"Target variable statistics: Mean={stats['mean']:.2f}, Median={stats['median']:.2f}, Std={stats['std']:.2f}",
            "evidence": [f"Mean: {stats['mean']:.2f}", f"Median: {stats['median']:.2f}", 
                        f"Std Dev: {stats['std']:.2f}", f"Range: {stats['min']:.2f} - {stats['max']:.2f}"],
            "priority": "medium",
            "category": "statistics",
        })
        
        # Skewness insight
        if abs(target.skew()) > 2:
            insights.append({
                "title": "Target Variable Skewness",
                "description": f"Target variable is highly skewed ({target.skew():.2f}). Consider log transformation for better model performance.",
                "evidence": [f"Skewness: {target.skew():.2f}"],
                "priority": "medium",
                "category": "distribution",
            })
    
    # 2. Feature importance insights (if model trained)
    if model_results and model_results[0].get("is_trained"):
        best_model = max(model_results, key=lambda x: x.get("R2", x.get("F1", 0)))
        
        if problem_type == "regression":
            insights.append({
                "title": f"Best Model Performance: {best_model['name']}",
                "description": f"The best performing model is {best_model['name']} with R²={best_model['R2']:.4f}",
                "evidence": [f"R²: {best_model['R2']:.4f}", 
                            f"MAE: {best_model['MAE']:.4f}",
                            f"RMSE: {best_model['RMSE']:.4f}"],
                "priority": "high",
                "category": "performance",
            })
            
            if best_model['R2'] < 0.5:
                recommendations.append({
                    "title": "Improve Model Performance",
                    "description": f"Current best R² is {best_model['R2']:.4f}, which explains only {best_model['R2']*100:.1f}% of variance. Consider feature engineering, more data, or different algorithms.",
                    "evidence": [f"Best R²: {best_model['R2']:.4f}"],
                    "impact": "high",
                    "effort": "high",
                    "category": "modeling",
                })
        else:
            insights.append({
                "title": f"Best Model Performance: {best_model['name']}",
                "description": f"The best performing model is {best_model['name']} with F1={best_model['F1']:.4f}",
                "evidence": [f"F1 Score: {best_model['F1']:.4f}", 
                            f"Accuracy: {best_model['Accuracy']:.4f}",
                            f"ROC-AUC: {best_model.get('ROC_AUC', 'N/A')}"],
                "priority": "high",
                "category": "performance",
            })
    
    # 3. Data quality insights
    missing_pct = (df.isnull().sum().sum() / (df.shape[0] * df.shape[1])) * 100
    if missing_pct > 5:
        insights.append({
            "title": "Data Quality Concern",
            "description": f"Dataset has {missing_pct:.1f}% missing values overall.",
            "evidence": [f"Total missing cells: {(df.isnull().sum().sum())}", 
                        f"Missing percentage: {missing_pct:.1f}%"],
            "priority": "medium",
            "category": "data_quality",
        })
    
    duplicates = df.duplicated().sum()
    if duplicates > 0:
        insights.append({
            "title": "Duplicate Records",
            "description": f"Found {duplicates} duplicate rows ({(duplicates/len(df))*100:.2f}% of data).",
            "evidence": [f"Duplicate count: {duplicates}", f"Percentage: {(duplicates/len(df))*100:.2f}%"],
            "priority": "medium",
            "category": "data_quality",
        })
    
    # 4. General recommendations
    recommendations.append({
        "title": "Validate with Domain Experts",
        "description": "Review the findings with domain experts to ensure the insights align with business knowledge and constraints.",
        "evidence": [],
        "impact": "high",
        "effort": "low",
        "category": "validation",
    })
    
    return {
        "insights": insights,
        "recommendations": recommendations,
        "kpis": [],  # Could be expanded
        "questions": [
            "What factors most influence the target variable?",
            "Are there segments of the data with different patterns?",
            "How does the target variable change over time?",
            "What interventions might improve the target outcome?",
            "Are there any data quality issues affecting the analysis?",
        ],
    }

# 
# REPORT GENERATION
# 
def generate_html_report(report_data: Dict[str, Any]) -> str:
    """Generate HTML report."""
    html = f"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{report_data.get('title', 'ML Analysis Report')}</title>
    <style>
        * {{ margin: 0; padding: 0; box-sizing: border-box; }}
        body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; line-height: 1.6; color: #333; background: #f5f5f5; }}
        .container {{ max-width: 1200px; margin: 0 auto; padding: 20px; }}
        header {{ background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; padding: 40px; text-align: center; border-radius: 8px; margin-bottom: 30px; }}
        header h1 {{ font-size: 2.5em; margin-bottom: 10px; }}
        header p {{ opacity: 0.9; }}
        .card {{ background: white; border-radius: 8px; padding: 25px; margin-bottom: 20px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }}
        .card h2 {{ color: #667eea; border-bottom: 2px solid #667eea; padding-bottom: 10px; margin-bottom: 20px; }}
        .metric-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 15px; margin-bottom: 20px; }}
        .metric-card {{ background: #f8f9fa; padding: 20px; border-radius: 8px; text-align: center; }}
        .metric-value {{ font-size: 2em; font-weight: bold; color: #667eea; }}
        .metric-label {{ color: #666; margin-top: 5px; }}
        table {{ width: 100%; border-collapse: collapse; margin-top: 15px; }}
        th, td {{ padding: 12px; text-align: left; border-bottom: 1px solid #eee; }}
        th {{ background: #667eea; color: white; }}
        tr:hover {{ background: #f5f5f5; }}
        .badge {{ display: inline-block; padding: 4px 8px; border-radius: 4px; font-size: 0.8em; margin-right: 5px; }}
        .badge-critical {{ background: #dc3545; color: white; }}
        .badge-warning {{ background: #ffc107; color: #333; }}
        .badge-info {{ background: #17a2b8; color: white; }}
        .insight-card {{ background: #f8f9fa; padding: 20px; border-radius: 8px; margin-bottom: 15px; border-left: 4px solid #667eea; }}
        .insight-card h3 {{ color: #333; margin-bottom: 10px; }}
        .insight-card p {{ color: #666; }}
        .evidence {{ background: white; padding: 10px; border-radius: 4px; margin: 10px 0; font-family: monospace; font-size: 0.9em; }}
        .footer {{ text-align: center; padding: 20px; color: #666; }}
    </style>
</head>
<body>
    <div class="container">
        <header>
            <h1>{report_data.get('title', 'ML Analysis Report')}</h1>
            <p>Generated: {report_data.get('generated_at', datetime.now().strftime('%Y-%m-%d %H:%M:%S'))}</p>
            <p>Dataset: {report_data.get('dataset_name', 'Unknown')}</p>
        </header>
        
        <div class="card">
            <h2> Data Overview</h2>
            <div class="metric-grid">
                <div class="metric-card">
                    <div class="metric-value">{report_data.get('rows', 0):,}</div>
                    <div class="metric-label">Rows</div>
                </div>
                <div class="metric-card">
                    <div class="metric-value">{report_data.get('columns', 0)}</div>
                    <div class="metric-label">Columns</div>
                </div>
                <div class="metric-card">
                    <div class="metric-value">{report_data.get('missing_percentage', 0):.2f}%</div>
                    <div class="metric-label">Missing Values</div>
                </div>
                <div class="metric-card">
                    <div class="metric-value">{report_data.get('duplicates', 0):,}</div>
                    <div class="metric-label">Duplicates</div>
                </div>
            </div>
        </div>
        
        <div class="card">
            <h2> Data Quality Issues</h2>
            {generate_issues_html(report_data.get('issues', []))}
        </div>
        
        <div class="card">
            <h2> Column Statistics</h2>
            {generate_columns_html(report_data.get('column_stats', {}))}
        </div>
        
        <div class="card">
            <h2> Model Performance</h2>
            {generate_models_html(report_data.get('model_results', []))}
        </div>
        
        <div class="card">
            <h2> Business Insights</h2>
            {generate_insights_html(report_data.get('insights', []))}
        </div>
        
        <div class="card">
            <h2> Recommendations</h2>
            {generate_recommendations_html(report_data.get('recommendations', []))}
        </div>
        
        <div class="footer">
            <p>Report generated by ML Automation Platform</p>
            <p>{report_data.get('generated_at', datetime.now().strftime('%Y-%m-%d %H:%M:%S'))}</p>
        </div>
    </div>
</body>
</html>
"""
    return html

def generate_issues_html(issues: List[Dict]) -> str:
    """Generate HTML for issues."""
    if not issues:
        return '<p style="color: #28a745;"> No data quality issues detected.</p>'
    
    html = '<table><thead><tr><th>Severity</th><th>Category</th><th>Column</th><th>Description</th><th>Recommendation</th></tr></thead><tbody>'
    
    for issue in issues:
        severity_class = f"badge-{issue['severity']}"
        html += f"""
        <tr>
            <td><span class="badge {severity_class}">{issue['severity']}</span></td>
            <td>{issue['category']}</td>
            <td>{issue.get('column', 'Dataset')}</td>
            <td>{issue['description']}</td>
            <td>{issue['recommendation']}</td>
        </tr>
        """
    
    html += '</tbody></table>'
    return html

def generate_columns_html(column_stats: Dict) -> str:
    """Generate HTML for column statistics."""
    if not column_stats:
        return '<p>No column statistics available.</p>'
    
    html = '<table><thead><tr><th>Column</th><th>Type</th><th>Missing %</th><th>Unique</th><th>Mean</th><th>Std</th></tr></thead><tbody>'
    
    for col, stats in column_stats.items():
        html += f"""
        <tr>
            <td>{col}</td>
            <td>{stats.get('dtype', 'Unknown')}</td>
            <td>{stats.get('missing_pct', 0):.2f}%</td>
            <td>{stats.get('unique', 0)}</td>
            <td>{stats.get('mean', 'N/A')}</td>
            <td>{stats.get('std', 'N/A')}</td>
        </tr>
        """
    
    html += '</tbody></table>'
    return html

def generate_models_html(model_results: List[Dict]) -> str:
    """Generate HTML for model results."""
    if not model_results:
        return '<p>No model results available.</p>'
    
    html = '<table><thead><tr><th>Model</th><th>R² / F1</th><th>MAE / Accuracy</th><th>RMSE / Precision</th><th>Training Time</th></tr></thead><tbody>'
    
    for result in model_results:
        if result.get('is_trained'):
            if result.get('problem_type') == 'regression':
                html += f"""
                <tr>
                    <td><strong>{result['name']}</strong></td>
                    <td>{result.get('R2', 'N/A')}</td>
                    <td>{result.get('MAE', 'N/A')}</td>
                    <td>{result.get('RMSE', 'N/A')}</td>
                    <td>{result.get('training_time', 0)}s</td>
                </tr>
                """
            else:
                html += f"""
                <tr>
                    <td><strong>{result['name']}</strong></td>
                    <td>{result.get('F1', 'N/A')}</td>
                    <td>{result.get('Accuracy', 'N/A')}</td>
                    <td>{result.get('Precision', 'N/A')}</td>
                    <td>{result.get('training_time', 0)}s</td>
                </tr>
                """
    
    html += '</tbody></table>'
    return html

def generate_insights_html(insights: List[Dict]) -> str:
    """Generate HTML for insights."""
    if not insights:
        return '<p>No insights generated.</p>'
    
    html = ''
    for insight in insights:
        priority_color = {"high": "#dc3545", "medium": "#ffc107", "low": "#28a745"}.get(insight['priority'], "#667eea")
        html += f"""
        <div class="insight-card" style="border-left-color: {priority_color}">
            <h3>{insight['title']}</h3>
            <p>{insight['description']}</p>
            <div class="evidence">
                <strong>Evidence:</strong><br>
                {'<br>'.join(insight['evidence'])}
            </div>
        </div>
        """
    
    return html

def generate_recommendations_html(recommendations: List[Dict]) -> str:
    """Generate HTML for recommendations."""
    if not recommendations:
        return '<p>No recommendations.</p>'
    
    html = '<table><thead><tr><th>Recommendation</th><th>Impact</th><th>Effort</th><th>Category</th></tr></thead><tbody>'
    
    for rec in recommendations:
        html += f"""
        <tr>
            <td><strong>{rec['title']}</strong><br><small>{rec['description'][:100]}...</small></td>
            <td>{rec['impact']}</td>
            <td>{rec['effort']}</td>
            <td>{rec['category']}</td>
        </tr>
        """
    
    html += '</tbody></table>'
    return html

def generate_excel_report(report_data: Dict[str, Any]) -> io.BytesIO:
    """Generate Excel report."""
    output = io.BytesIO()
    
    with pd.ExcelWriter(output, engine='openpyxl') as writer:
        # Data Overview sheet
        overview_df = pd.DataFrame([
            {"Metric": "Rows", "Value": report_data.get('rows', 0)},
            {"Metric": "Columns", "Value": report_data.get('columns', 0)},
            {"Metric": "Missing Percentage", "Value": report_data.get('missing_percentage', 0)},
            {"Metric": "Duplicates", "Value": report_data.get('duplicates', 0)},
            {"Metric": "Generated At", "Value": report_data.get('generated_at', '')},
        ])
        overview_df.to_excel(writer, sheet_name="Data Overview", index=False)
        
        # Column Statistics sheet
        if report_data.get('column_stats'):
            col_df = pd.DataFrame(report_data['column_stats']).T
            col_df.to_excel(writer, sheet_name="Column Statistics")
        
        # Model Results sheet
        if report_data.get('model_results'):
            model_df = pd.DataFrame(report_data['model_results'])
            model_df.to_excel(writer, sheet_name="Model Results", index=False)
        
        # Issues sheet
        if report_data.get('issues'):
            issues_df = pd.DataFrame(report_data['issues'])
            issues_df.to_excel(writer, sheet_name="Data Quality Issues", index=False)
        
        # Insights sheet
        if report_data.get('insights'):
            insights_df = pd.DataFrame(report_data['insights'])
            insights_df.to_excel(writer, sheet_name="Insights", index=False)
        
        # Recommendations sheet
        if report_data.get('recommendations'):
            recs_df = pd.DataFrame(report_data['recommendations'])
            recs_df.to_excel(writer, sheet_name="Recommendations", index=False)
    
    output.seek(0)
    return output

def generate_json_report(report_data: Dict[str, Any]) -> str:
    """Generate JSON report."""
    return json.dumps(report_data, indent=2, default=str)

# 
# MAIN APPLICATION
# 
def main():
    """Main application function."""
    
    # Initialize session state
    if "data" not in st.session_state:
        st.session_state.data = None
        st.session_state.profile = None
        st.session_state.issues = None
        st.session_state.target_column = None
        st.session_state.problem_type = None
        st.session_state.model_results = None
        st.session_state.cleaned_data = None
        st.session_state.engineered_data = None
        st.session_state.step = "upload"
    
    # Sidebar
    with st.sidebar:
        st.title(" ML Automation")
        st.markdown("---")
        
        # Navigation
        page = st.selectbox(
            "Navigation",
            [" Data Upload", " Data Quality", " Data Cleaning", 
             " EDA & Visualization", " Feature Engineering", 
             " ML Pipeline", " Hyperparameter Tuning",
             " Explainability", " Predictions", 
             " Business Intelligence", " Reports"],
        )
        
        st.markdown("---")
        
        # Data info
        if st.session_state.data is not None:
            st.subheader("Dataset Info")
            st.metric("Rows", f"{len(st.session_state.data):,}")
            st.metric("Columns", st.session_state.data.shape[1])
            st.metric("Missing %", f"{st.session_state.profile.get('missing_percentage', 0):.2f}%")
            
            if st.session_state.target_column:
                st.success(f"Target: **{st.session_state.target_column}**")
        
        # Reset
        if st.button(" Reset All Data"):
            st.session_state.data = None
            st.session_state.profile = None
            st.session_state.issues = None
            st.session_state.target_column = None
            st.session_state.problem_type = None
            st.session_state.model_results = None
            st.session_state.cleaned_data = None
            st.session_state.engineered_data = None
            st.rerun()
        
        st.markdown("---")
        st.caption("ML Automation Platform v1.0")
    
    # Main content based on page
    if "Data Upload" in page:
        show_upload_page()
    elif "Data Quality" in page:
        show_quality_page()
    elif "Data Cleaning" in page:
        show_cleaning_page()
    elif "EDA" in page or "Visualization" in page:
        show_eda_page()
    elif "Feature Engineering" in page:
        show_feature_engineering_page()
    elif "ML Pipeline" in page:
        show_ml_pipeline_page()
    elif "Hyperparameter" in page or "Tuning" in page:
        show_tuning_page()
    elif "Explainability" in page:
        show_explainability_page()
    elif "Predictions" in page:
        show_predictions_page()
    elif "Business Intelligence" in page:
        show_business_intelligence_page()
    elif "Reports" in page:
        show_reports_page()

# 
# PAGE: DATA UPLOAD
# 
def show_upload_page():
    """Show data upload page."""
    st.title(" Data Upload")
    st.markdown(HELLO_MESSAGE)
    
    # File uploader
    uploaded_file = st.file_uploader(
        "Upload your dataset",
        type=["csv", "xlsx", "xls", "json", "parquet"],
        help="Supported formats: CSV, Excel, JSON, Parquet",
    )
    
    # Load data based on file type
    if uploaded_file is not None:
        file_type = uploaded_file.name.split(".")[-1].lower()
        
        with st.spinner("Loading data..."):
            if file_type == "csv":
                df = load_csv(uploaded_file)
            elif file_type in ["xlsx", "xls"]:
                df = load_excel(uploaded_file)
            elif file_type == "json":
                df = load_json(uploaded_file)
            elif file_type == "parquet":
                df = load_parquet(uploaded_file)
            else:
                st.error(f"Unsupported file type: {file_type}")
                return
        
        if df is not None and len(df) > 0:
            st.session_state.data = df
            st.session_state.profile = profile_data(df)
            st.session_state.issues = analyze_data_quality(df, st.session_state.profile)
            
            st.success(f" Loaded {len(df):,} rows with {len(df.columns)} columns")
            
            # Display data preview
            st.subheader("Data Preview")
            st.dataframe(df.head(10), use_container_width=True)
            
            # Basic statistics
            st.subheader("Quick Statistics")
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Total Rows", f"{len(df):,}")
            col2.metric("Total Columns", len(df.columns))
            col3.metric("Missing Values", f"{df.isnull().sum().sum():,}")
            col4.metric("Duplicate Rows", f"{df.duplicated().sum():,}")
            
            # Column list
            with st.expander(" View All Columns"):
                col_list = [{"Column": col, "Type": str(df[col].dtype), 
                           "Non-Null": df[col].notna().sum(), 
                           "Unique": df[col].nunique(),
                           "Missing %": f"{df[col].isnull().sum() / len(df) * 100:.2f}%"}
                          for col in df.columns]
                st.dataframe(pd.DataFrame(col_list), use_container_width=True)
            
            st.markdown("---")
            st.info(" Data loaded! Navigate to **Data Quality** to analyze your dataset.")
        else:
            st.error("Could not load data. Please check the file format.")
    
    # Example datasets
    st.markdown("---")
    st.subheader(" Try with Example Dataset")
    
    example_option = st.selectbox(
        "Select an example dataset",
        ["Customer Churn Prediction", "Iris Classification", "Breast Cancer", 
         "Housing Prices", "Wine Quality"],
    )
    
    if st.button("Load Example Dataset"):
        df = get_example_dataset(example_option)
        
        if len(df) > 0:
            st.session_state.data = df
            st.session_state.profile = profile_data(df)
            st.session_state.issues = analyze_data_quality(df, st.session_state.profile)
            
            st.success(f" Loaded {len(df):,} rows with {len(df.columns)} columns")
            st.dataframe(df.head(10), use_container_width=True)
    
    # Target selection
    if st.session_state.data is not None:
        st.markdown("---")
        st.subheader(" Select Target Variable")
        
        df = st.session_state.data
        
        # Auto-detect potential target columns
        potential_targets = []
        for col in df.columns:
            col_lower = col.lower()
            if col_lower in ["target", "target_variable", "label", "y", "output", 
                            "class", "churn", "purchase", "sales", "revenue", "price"]:
                potential_targets.append(col)
        
        if potential_targets:
            st.info(f" Auto-detected potential targets: {', '.join(potential_targets)}")
        
        target_col = st.selectbox(
            "Target Column",
            df.columns.tolist(),
            index=df.columns.tolist().index(potential_targets[0]) if potential_targets else 0,
        )
        
        if st.button(" Set Target & Detect Problem Type"):
            st.session_state.target_column = target_col
            target_series = df[target_col]
            
            # Detect problem type
            if pd.api.types.is_numeric_dtype(target_series):
                if target_series.nunique() > 20:
                    st.session_state.problem_type = "regression"
                    st.success(" Problem type: **Regression**")
                else:
                    st.session_state.problem_type = "classification"
                    st.success(f" Problem type: **Classification** ({target_series.nunique()} classes)")
            else:
                st.session_state.problem_type = "classification"
                st.success(f" Problem type: **Classification** ({target_series.nunique()} classes)")
            
            st.rerun()

# 
# PAGE: DATA QUALITY
# 
def show_quality_page():
    """Show data quality page."""
    st.title(" Data Quality Analysis")
    
    if st.session_state.data is None:
        st.warning(" Please upload data first!")
        return
    
    df = st.session_state.data
    profile = st.session_state.profile
    issues = st.session_state.issues
    
    # Summary
    st.subheader(" Data Overview")
    
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Rows", f"{profile['rows']:,}")
    col2.metric("Total Columns", profile['columns'])
    col3.metric("Missing Values", f"{profile['missing_percentage']:.2f}%")
    col4.metric("Duplicates", f"{profile['duplicates']:,}")
    
    # Column type breakdown
    st.markdown("---")
    st.subheader(" Column Types")
    
    type_counts = {
        "Numerical": len(profile["numerical_columns"]),
        "Categorical": len(profile["categorical_columns"]),
        "Datetime": len(profile["datetime_columns"]),
    }
    
    type_df = pd.DataFrame({
        "Type": list(type_counts.keys()),
        "Count": list(type_counts.values()),
    })
    
    st.dataframe(type_df, use_container_width=True)
    
    # Quality issues
    st.markdown("---")
    st.subheader(" Data Quality Issues")
    
    critical_issues = [i for i in issues if i["severity"] == "critical"]
    warning_issues = [i for i in issues if i["severity"] == "warning"]
    info_issues = [i for i in issues if i["severity"] == "info"]
    
    col1, col2, col3 = st.columns(3)
    col1.metric("Critical", len(critical_issues))
    col2.metric("Warning", len(warning_issues))
    col3.metric("Info", len(info_issues))
    
    # Display issues by severity
    if critical_issues:
        st.markdown("#### Critical Issues")
        for issue in critical_issues:
            with st.expander(f"{issue['column'] or 'Dataset'} - {issue['description'][:60]}..."):
                st.error(issue["description"])
                st.info(f" Recommendation: {issue['recommendation']}")
                st.caption(f"Action: **{issue['suggested_action']}**")
    
    if warning_issues:
        st.markdown("#### Warning Issues")
        for issue in warning_issues[:10]:  # Limit to 10
            with st.expander(f"{issue['column'] or 'Dataset'} - {issue['description'][:60]}..."):
                st.warning(issue["description"])
                st.info(f" Recommendation: {issue['recommendation']}")
    
    if info_issues:
        st.markdown("#### Informational")
        for issue in info_issues[:5]:
            with st.expander(f"{issue['column'] or 'Dataset'} - {issue['description'][:60]}..."):
                st.info(issue["description"])
    
    # Column details
    st.markdown("---")
    st.subheader(" Column Details")
    
    col_details = []
    for col, info in profile["column_profiles"].items():
        col_details.append({
            "Column": col,
            "Type": info["dtype"],
            "Missing %": f"{info['missing_pct']:.2f}%",
            "Unique": info["unique"],
            "Unique %": f"{info['unique_pct']:.2f}%",
        })
    
    st.dataframe(pd.DataFrame(col_details), use_container_width=True)

# 
# PAGE: DATA CLEANING
# 
def show_cleaning_page():
    """Show data cleaning page."""
    st.title(" Data Cleaning")
    
    if st.session_state.data is None:
        st.warning(" Please upload data first!")
        return
    
    df = st.session_state.data
    issues = st.session_state.issues
    
    st.subheader(" Cleaning Recommendations")
    
    st.info("""
    Apply cleaning operations based on data quality analysis.
    Use the checkboxes to select which operations to apply.
    """)
    
    # Cleaning options
    cleaning_options = {}
    
    for issue in issues:
        if issue["suggested_action"] == "apply":
            col = issue.get("column")
            cleaning_options[f"{issue['category']} - {col or 'Dataset'}"] = {
                "issue": issue,
                "selected": False,
            }
        elif issue["suggested_action"] == "exclude" and issue.get("column"):
            cleaning_options[f"Exclude - {issue['column']}"] = {
                "issue": issue,
                "selected": False,
            }
    
    if not cleaning_options:
        st.success(" No cleaning operations needed!")
        return
    
    # Display cleaning options
    for name, option in cleaning_options.items():
        with st.expander(name):
            st.write(f"**Issue:** {option['issue']['description']}")
            st.write(f"**Recommendation:** {option['issue']['recommendation']}")
            option["selected"] = st.checkbox("Apply this recommendation", key=name)
    
    # Apply cleaning
    st.markdown("---")
    
    if st.button(" Apply Selected Cleaning Operations", type="primary"):
        cleaned_df = df.copy()
        applied = []
        
        for name, option in cleaning_options.items():
            if option["selected"]:
                issue = option["issue"]
                col = issue.get("column")
                
                if issue["suggested_action"] == "exclude" and col:
                    if col in cleaned_df.columns:
                        cleaned_df = cleaned_df.drop(columns=[col])
                        applied.append(f"Excluded column: {col}")
                
                elif issue["suggested_action"] == "apply":
                    if issue["category"] == "missing_values" and col:
                        method = issue.get("action_params", {}).get("method", "median")
                        if method == "median" and pd.api.types.is_numeric_dtype(cleaned_df[col]):
                            cleaned_df[col] = cleaned_df[col].fillna(cleaned_df[col].median())
                            applied.append(f"Imputed {col} with median")
                        elif method == "mode":
                            cleaned_df[col] = cleaned_df[col].fillna(cleaned_df[col].mode().iloc[0])
                            applied.append(f"Imputed {col} with mode")
                    
                    elif issue["category"] == "duplicates":
                        initial_len = len(cleaned_df)
                        cleaned_df = cleaned_df.drop_duplicates()
                        removed = initial_len - len(cleaned_df)
                        applied.append(f"Removed {removed} duplicates")
                    
                    elif issue["category"] == "impossible_values":
                        if col and issue.get("action_params", {}).get("fix") == "replace_negative":
                            cleaned_df.loc[cleaned_df[col] < 0, col] = np.nan
                            cleaned_df[col] = cleaned_df[col].fillna(cleaned_df[col].median())
                            applied.append(f"Replaced negative values in {col}")
                        elif col and issue.get("action_params", {}).get("fix") == "replace_outliers":
                            cleaned_df.loc[cleaned_df[col] > 120, col] = np.nan
                            cleaned_df[col] = cleaned_df[col].fillna(cleaned_df[col].median())
                            applied.append(f"Replaced outlier values in {col}")
                    
                    elif issue["category"] == "skewness" and col and issue.get("action_params", {}).get("transform") == "log":
                        if (cleaned_df[col] > 0).all():
                            cleaned_df[f"{col}_log"] = np.log(cleaned_df[col])
                            applied.append(f"Created log transform for {col}")
        
        st.session_state.cleaned_data = cleaned_df
        
        st.success(f" Applied {len(applied)} cleaning operations")
        
        # Show applied operations
        st.subheader("Applied Operations")
        for action in applied:
            st.markdown(f"-  {action}")
        
        # Show before/after
        col1, col2 = st.columns(2)
        col1.metric("Before Shape", f"{df.shape[0]} rows, {df.shape[1]} cols")
        col2.metric("After Shape", f"{cleaned_df.shape[0]} rows, {cleaned_df.shape[1]} cols")
        
        # Preview cleaned data
        st.markdown("---")
        st.subheader("Cleaned Data Preview")
        st.dataframe(cleaned_df.head(10), use_container_width=True)

# 
# PAGE: EDA & VISUALIZATION
# 
def show_eda_page():
    """Show EDA page."""
    st.title(" Exploratory Data Analysis")
    
    if st.session_state.data is None:
        st.warning(" Please upload data first!")
        return
    
    df = st.session_state.data
    
    st.info(EDA_TEXT)
    
    # Data overview
    st.subheader(" Dataset Overview")
    
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Rows", f"{len(df):,}")
    col2.metric("Columns", len(df.columns))
    col3.metric("Missing %", f"{df.isnull().sum().sum() / (df.shape[0] * df.shape[1]) * 100:.2f}%")
    col4.metric("Duplicates %", f"{df.duplicated().sum() / len(df) * 100:.2f}%")
    col5.metric("Memory (MB)", f"{df.memory_usage(deep=True).sum() / (1024*1024):.2f}")
    
    # Column types
    st.markdown("---")
    st.subheader(" Column Types")
    
    numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
    datetime_cols = df.select_dtypes(include=['datetime']).columns.tolist()
    
    type_data = pd.DataFrame({
        "Type": ["Numerical", "Categorical", "Datetime", "Total"],
        "Count": [len(numerical_cols), len(categorical_cols), len(datetime_cols), len(df.columns)],
    })
    
    st.dataframe(type_data, use_container_width=True)
    
    # Univariate analysis
    st.markdown("---")
    st.subheader(" Univariate Analysis")
    
    analysis_type = st.selectbox(
        "Analysis Type",
        ["Numerical Columns", "Categorical Columns"],
    )
    
    if analysis_type == "Numerical Columns":
        if numerical_cols:
            selected_col = st.selectbox("Select Column", numerical_cols)
            
            if selected_col:
                col1, col2 = st.columns(2)
                
                with col1:
                    st.plotly_chart(create_histogram(df, selected_col), use_container_width=True)
                
                with col2:
                    st.plotly_chart(create_boxplot(df, selected_col), use_container_width=True)
                
                # Statistics
                st.subheader("Statistics")
                series = df[selected_col].dropna()
                
                stats_df = pd.DataFrame({
                    "Statistic": ["Count", "Mean", "Std", "Min", "Q25", "Median", "Q75", "Max", "Skewness", "Kurtosis"],
                    "Value": [
                        len(series),
                        round(series.mean(), 4),
                        round(series.std(), 4),
                        round(series.min(), 4),
                        round(series.quantile(0.25), 4),
                        round(series.median(), 4),
                        round(series.quantile(0.75), 4),
                        round(series.max(), 4),
                        round(series.skew(), 4),
                        round(series.kurtosis(), 4),
                    ],
                })
                
                st.dataframe(stats_df, use_container_width=True)
        else:
            st.info("No numerical columns found.")
    
    else:  # Categorical
        if categorical_cols:
            selected_col = st.selectbox("Select Column", categorical_cols)
            
            if selected_col:
                st.plotly_chart(create_bar_chart(df, selected_col), use_container_width=True)
                
                # Value counts
                st.subheader("Value Counts")
                counts = df[selected_col].value_counts()
                counts_df = pd.DataFrame({
                    "Value": counts.index.astype(str),
                    "Count": counts.values,
                    "Percentage": (counts.values / len(df) * 100).round(2),
                })
                st.dataframe(counts_df, use_container_width=True)
        else:
            st.info("No categorical columns found.")
    
    # Correlation analysis
    st.markdown("---")
    st.subheader(" Correlation Analysis")
    
    if len(numerical_cols) > 1:
        st.plotly_chart(create_correlation_heatmap(df), use_container_width=True)
    else:
        st.info("Need at least 2 numerical columns for correlation analysis.")
    
    # Target analysis
    if st.session_state.target_column:
        st.markdown("---")
        st.subheader(" Target Analysis")
        
        target_col = st.session_state.target_column
        problem_type = st.session_state.problem_type
        
        fig1, fig2, is_imbalanced, extra_info = create_target_analysis(df, target_col, problem_type)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.plotly_chart(fig1, use_container_width=True)
        
        with col2:
            st.plotly_chart(fig2, use_container_width=True)
        
        if problem_type == "classification":
            st.markdown("**Class Distribution:**")
            st.json(extra_info)
            
            if is_imbalanced:
                st.warning(" **Class Imbalance Detected!** Consider using stratified sampling, class weights, or SMOTE.")
        else:
            st.markdown("**Target Statistics:**")
            st.json(extra_info)

# 
# PAGE: FEATURE ENGINEERING
# 
def show_feature_engineering_page():
    """Show feature engineering page."""
    st.title(" Feature Engineering")
    
    if st.session_state.data is None:
        st.warning(" Please upload data first!")
        return
    
    if st.session_state.target_column is None:
        st.warning(" Please select a target column first!")
        return
    
    df = st.session_state.data
    problem_type = st.session_state.problem_type
    target_col = st.session_state.target_column
    
    st.info(FEATURE_ENGINEERING_TEXT)
    
    st.subheader(" Configure Feature Engineering")
    
    col1, col2 = st.columns(2)
    
    with col1:
        extract_datetime = st.checkbox("Extract datetime features", value=True)
        log_transform = st.checkbox("Log transform skewed columns", value=True)
        create_interactions = st.checkbox("Create interaction features", value=False)
    
    with col2:
        encode_categorical = st.checkbox("Encode categorical features", value=True)
        create_ratios = st.checkbox("Create ratio features", value=False)
        select_features = st.checkbox("Feature selection", value=True)
    
    if st.button(" Run Feature Engineering", type="primary"):
        with st.spinner("Engineering features..."):
            result = engineer_features(df, problem_type, target_col)
            
            st.session_state.engineered_data = result["df"]
            
            st.success(f" Feature engineering complete!")
            st.balloons()
            
            # Summary
            st.subheader(" Feature Engineering Summary")
            
            col1, col2, col3 = st.columns(3)
            col1.metric("Original Features", result["feature_count_original"])
            col2.metric("Engineered Features", result["feature_count_engineered"])
            col3.metric("Features Added", len(result["features_created"]))
            
            st.markdown("---")
            
            # Features created
            if result["features_created"]:
                st.subheader(" Features Created")
                created_df = pd.DataFrame({
                    "Feature": result["features_created"],
                    "Source": ["Original"] * len(result["features_created"]),
                })
                st.dataframe(created_df, use_container_width=True)
            
            # Features removed
            if result["features_removed"]:
                st.subheader(" Features Removed")
                st.info(", ".join(result["features_removed"]))
            
            # Preview engineered data
            st.markdown("---")
            st.subheader(" Engineered Data Preview")
            st.dataframe(result["df"].head(10), use_container_width=True)
            
            st.markdown("---")
            st.info(" Feature engineering complete! Navigate to **ML Pipeline** to train models.")

# 
# PAGE: ML PIPELINE
# 
def show_ml_pipeline_page():
    """Show ML pipeline page."""
    st.title(" ML Pipeline")
    
    if st.session_state.data is None:
        st.warning(" Please upload data first!")
        return
    
    if st.session_state.target_column is None:
        st.warning(" Please select a target column first!")
        return
    
    st.info(ML_TEXT)
    
    # Data selection
    st.subheader(" Select Data")
    
    use_cleaned = st.checkbox("Use cleaned data (if available)", value=False)
    use_engineered = st.checkbox("Use engineered features (if available)", value=True)
    
    if use_engineered and st.session_state.engineered_data is not None:
        data = st.session_state.engineered_data
        data_source = "Engineered Features"
    elif use_cleaned and st.session_state.cleaned_data is not None:
        data = st.session_state.cleaned_data
        data_source = "Cleaned Data"
    else:
        data = st.session_state.data
        data_source = "Original Data"
    
    st.info(f"Using: **{data_source}**")
    
    # Parameters
    col1, col2 = st.columns(2)
    
    with col1:
        test_size = st.slider("Test Size", 0.1, 0.4, 0.2, 0.05)
    
    with col2:
        cv_folds = st.slider("Cross-Validation Folds", 3, 10, 5)
    
    # Run ML pipeline
    if st.button(" Train & Compare Models", type="primary"):
        with st.spinner("Training models..."):
            try:
                results = train_models(data, st.session_state.target_column, 
                                      st.session_state.problem_type, test_size, cv_folds)
                
                st.session_state.model_results = results
                
                st.success(" Model training complete!")
                st.balloons()
            except Exception as e:
                st.error(f"Error training models: {str(e)}")
                st.exception(e)
                return
    
    # Display results
    if st.session_state.model_results is not None:
        results = st.session_state.model_results
        
        st.markdown("---")
        st.subheader(" Model Comparison")
        
        # Best model
        trained_results = [r for r in results["results"] if r["is_trained"]]
        
        if trained_results:
            if st.session_state.problem_type == "regression":
                best = max(trained_results, key=lambda x: x.get("R2", 0))
                metric_name = "R²"
                metric_value = best.get("R2", 0)
            else:
                best = max(trained_results, key=lambda x: x.get("F1", 0))
                metric_name = "F1"
                metric_value = best.get("F1", 0)
            
            st.success(f" **Best Model: {best['name']}** (Metric: {metric_name} = {metric_value:.4f})")
            
            # Metrics for best model
            col1, col2, col3 = st.columns(3)
            
            if st.session_state.problem_type == "regression":
                col1.metric("R²", f"{best.get('R2', 0):.4f}")
                col2.metric("MAE", f"{best.get('MAE', 0):.4f}")
                col3.metric("RMSE", f"{best.get('RMSE', 0):.4f}")
            else:
                col1.metric("F1 Score", f"{best.get('F1', 0):.4f}")
                col2.metric("Accuracy", f"{best.get('Accuracy', 0):.4f}")
                col3.metric("ROC-AUC", f"{best.get('ROC_AUC', 0):.4f}" if best.get('ROC_AUC') else "N/A")
            
            st.caption(f"Training time: {best.get('training_time', 0):.2f}s | CV {metric_name}: {best.get(f'CV_{metric_name.replace("R²", "R2").replace("F1", "F1")}_Mean', 0):.4f} ± {best.get(f'CV_{metric_name.replace("R²", "R2").replace("F1", "F1")}_Std', 0):.4f}")
        
        # Results table
        st.markdown("---")
        st.subheader(" All Models")
        
        results_df = pd.DataFrame([
            {
                "Model": r["name"],
                "Status": " Trained" if r["is_trained"] else "❌ Failed",
            }
            | {k: v for k, v in r.items() if k not in ["name", "is_trained", "model", "scaler", "error"]}
            for r in results["results"]
        ])
        
        st.dataframe(results_df, use_container_width=True, hide_index=True)
        
        # Individual model details
        st.markdown("---")
        st.subheader(" Model Details")
        
        selected_model = st.selectbox(
            "Select Model",
            [r["name"] for r in results["results"] if r["is_trained"]],
        )
        
        selected_result = next((r for r in results["results"] if r["name"] == selected_model), None)
        
        if selected_result and selected_result["is_trained"]:
            if st.session_state.problem_type == "regression":
                col1, col2, col3, col4 = st.columns(4)
                col1.metric("MAE", selected_result.get("MAE", 0))
                col2.metric("RMSE", selected_result.get("RMSE", 0))
                col3.metric("R²", selected_result.get("R2", 0))
                col4.metric("CV R²", f"{selected_result.get('CV_R2_Mean', 0):.4f} ± {selected_result.get('CV_R2_Std', 0):.4f}")
            else:
                col1, col2, col3, col4, col5 = st.columns(5)
                col1.metric("Accuracy", selected_result.get("Accuracy", 0))
                col2.metric("Precision", selected_result.get("Precision", 0))
                col3.metric("Recall", selected_result.get("Recall", 0))
                col4.metric("F1", selected_result.get("F1", 0))
                
                if selected_result.get("ROC_AUC"):
                    col5.metric("ROC-AUC", selected_result["ROC_AUC"])
                
                # Confusion matrix
                if selected_result.get("confusion_matrix"):
                    st.markdown("---")
                    st.subheader("Confusion Matrix")
                    
                    cm = np.array(selected_result["confusion_matrix"])
                    
                    fig_cm = go.Figure(data=go.Heatmap(
                        z=cm,
                        x=["Predicted 0", "Predicted 1"],
                        y=["Actual 0", "Actual 1"],
                        colorscale="Blues",
                        text=cm,
                        texttemplate="%{text}",
                        textfont={"size": 16},
                    ))
                    fig_cm.update_layout(height=400, title="Confusion Matrix")
                    st.plotly_chart(fig_cm, use_container_width=True)

    # Use Streamlit's built-in plotly chart support
    import plotly.graph_objects as go

# 
# PAGE: HYPERPARAMETER TUNING
# 
def show_tuning_page():
    """Show hyperparameter tuning page."""
    st.title(" Hyperparameter Tuning")
    
    if st.session_state.model_results is None:
        st.warning(" Please train models first!")
        return
    
    st.info(TUNING_TEXT)
    
    st.warning(" Hyperparameter tuning is a complex feature that requires integration with XGBoost/LightGBM/CatBoost hyperparameter spaces. This is a placeholder for the full implementation.")
    
    st.markdown("""
    **Currently Supported Methods:**
    - GridSearchCV
    - RandomizedSearchCV
    - Optuna (when available)
    
    **Would you like to implement full hyperparameter tuning?**
    """)
    
    if st.button("🔧 Show Implementation Guide"):
        st.markdown("""
        ### Implementation Guide
        
        1. **Define parameter grids** for each model type
        2. **Integrate with scikit-learn's GridSearchCV/RandomizedSearchCV**
        3. **Add Optuna integration** for Bayesian optimization
        4. **Display optimization progress** and best parameters
        
        Example code structure:
        
        ```python
        from sklearn.model_selection import GridSearchCV
        
        param_grid = {
            'n_estimators': [50, 100, 200],
            'max_depth': [5, 10, 15],
            'min_samples_split': [2, 5, 10],
        }
        
        grid_search = GridSearchCV(
            estimator=RandomForestRegressor(),
            param_grid=param_grid,
            cv=5,
            scoring='r2',
            n_jobs=-1,
        )
        
        grid_search.fit(X_train, y_train)
        
        print(f"Best parameters: {grid_search.best_params_}")
        print(f"Best score: {grid_search.best_score_:.4f}")
        ```
        """)

# 
# PAGE: EXPLAINABILITY
# 
def show_explainability_page():
    """Show model explainability page."""
    st.title(" Model Explainability")
    
    if st.session_state.model_results is None:
        st.warning(" Please train models first!")
        return
    
    st.info(EXPLAINABILITY_TEXT)
    
    # Select model
    trained_results = [r for r in st.session_state.model_results["results"] if r["is_trained"]]
    
    if not trained_results:
        st.warning("No trained models available.")
        return
    
    selected_model_name = st.selectbox(
        "Select Model for Explainability",
        [r["name"] for r in trained_results],
    )
    
    selected_model = next(r for r in trained_results if r["name"] == selected_model_name)
    
    # Generate explanations
    if st.button(" Generate Explanations", type="primary"):
        with st.spinner("Computing explanations..."):
            try:
                # Find model index
                model_index = next(
                    i for i, r in enumerate(st.session_state.model_results["results"])
                    if r["name"] == selected_model_name
                )
                
                explanations = generate_explanations(st.session_state.model_results, model_index)
                
                st.session_state.explanations = explanations
                
                st.success(" Explanations generated!")
            except Exception as e:
                st.error(f"Error generating explanations: {str(e)}")
                st.exception(e)
    
    # Display explanations
    if hasattr(st.session_state, 'explanations') and st.session_state.explanations:
        explanations = st.session_state.explanations
        
        # Feature importance
        if "feature_importance" in explanations and explanations["feature_importance"] is not None:
            st.subheader(" Feature Importance")
            
            fi_df = explanations["feature_importance"]
            
            fig_fi = go.Figure(data=go.Bar(
                x=fi_df["importance"],
                y=fi_df["feature"],
                orientation="h",
                marker_color="steelblue",
            ))
            fig_fi.update_layout(
                title="Feature Importance",
                height=400 + len(fi_df) * 20,
                yaxis={"categoryorder": "total ascending"},
            )
            st.plotly_chart(fig_fi, use_container_width=True)
            
            st.dataframe(fi_df, use_container_width=True)
        
        # SHAP values
        if "shap_ranking" in explanations and explanations["shap_ranking"]:
            st.subheader(" SHAP Feature Importance")
            
            shap_df = pd.DataFrame(explanations["shap_ranking"])
            
            fig_shap = go.Figure(data=go.Bar(
                x=shap_df["shap_importance"],
                y=shap_df["feature"],
                orientation="h",
                marker_color="coral",
            ))
            fig_shap.update_layout(
                title="SHAP Importance",
                height=400 + len(shap_df) * 20,
                yaxis={"categoryorder": "total ascending"},
            )
            st.plotly_chart(fig_shap, use_container_width=True)
        
        # Permutation importance
        if "permutation_importance" in explanations and explanations["permutation_importance"]:
            st.subheader(" Permutation Importance")
            
            perm_df = pd.DataFrame(explanations["permutation_importance"])
            
            fig_perm = go.Figure(data=go.Bar(
                x=perm_df["importance_mean"],
                y=perm_df["feature"],
                orientation="h",
                marker_color="seagreen",
            ))
            fig_perm.update_layout(
                title="Permutation Importance",
                height=400 + len(perm_df) * 20,
                yaxis={"categoryorder": "total ascending"},
            )
            st.plotly_chart(fig_perm, use_container_width=True)
        
        # Top features summary
        if "top_features" in explanations and explanations["top_features"]:
            st.subheader(" Top 10 Most Important Features")
            
            top_df = pd.DataFrame(explanations["top_features"])
            st.dataframe(top_df, use_container_width=True)

# 
# PAGE: PREDICTIONS
# 
def show_predictions_page():
    """Show predictions page."""
    st.title(" Predictions")
    
    if st.session_state.model_results is None:
        st.warning(" Please train models first!")
        return
    
    st.info(PREDICTION_TEXT)
    
    trained_results = [r for r in st.session_state.model_results["results"] if r["is_trained"]]
    
    if not trained_results:
        st.warning("No trained models available.")
        return
    
    # Use best model
    if st.session_state.problem_type == "regression":
        best_model = max(trained_results, key=lambda x: x.get("R2", 0))
    else:
        best_model = max(trained_results, key=lambda x: x.get("F1", 0))
    
    st.success(f"Using model: **{best_model['name']}**")
    
    # Single prediction
    st.subheader(" Single Prediction")
    
    feature_names = st.session_state.model_results["feature_columns"]
    
    # Create input form
    input_data = {}
    
    cols = st.columns(3)
    for i, col in enumerate(feature_names[:18]):  # Limit to 18 for UI
        with cols[i % 3]:
            # Get sample value from data
            data = st.session_state.data if st.session_state.data is not None else pd.DataFrame()
            
            if col in data.columns:
                sample_val = data[col].dropna().sample(1).iloc[0] if len(data[col].dropna()) > 0 else 0
                
                if pd.api.types.is_numeric_dtype(data[col]):
                    input_data[col] = st.number_input(f"{col}", value=float(sample_val) if pd.notna(sample_val) else 0.0)
                else:
                    input_data[col] = st.text_input(f"{col}", value=str(sample_val))
            else:
                input_data[col] = st.text_input(f"{col}", value="")
    
    if st.button(" Make Prediction", type="primary", use_container_width=True):
        try:
            result = predict_single(st.session_state.model_results, input_data)
            
            st.markdown("---")
            st.subheader("Prediction Result")
            
            if st.session_state.problem_type == "regression":
                st.metric("Predicted Value", f"{result['prediction']:,.2f}")
            else:
                st.metric("Prediction", result["prediction"])
                
                if "probability" in result:
                    st.metric("Probability", f"{result['probability']:.2%}")
                
                if "risk_category" in result:
                    risk_color = {"HIGH": "red", "MEDIUM": "orange", "LOW": "green"}.get(result["risk_category"], "gray")
                    st.markdown(f"**Risk Level:** {result['risk_category']}")
                    st.progress({"HIGH": 0.9, "MEDIUM": 0.6, "LOW": 0.3}.get(result["risk_category"], 0.5))
            
            if "class_probabilities" in result:
                st.markdown("---")
                st.subheader("Class Probabilities")
                prob_df = pd.DataFrame([
                    {"Class": "Class 0", "Probability": result["class_probabilities"]["class_0"]},
                    {"Class": "Class 1", "Probability": result["class_probabilities"]["class_1"]},
                ])
                st.dataframe(prob_df, use_container_width=True)
        
        except Exception as e:
            st.error(f"Prediction error: {str(e)}")
    
    # Batch prediction
    st.markdown("---")
    st.subheader(" Batch Prediction")
    
    st.markdown("Upload a CSV file with new data to make batch predictions.")
    
    batch_file = st.file_uploader("Upload CSV for batch prediction", type=["csv"])
    
    if batch_file is not None:
        batch_df = load_csv(batch_file)
        
        if batch_df is not None:
            st.info(f"Uploaded **{len(batch_df)}** records for prediction")
            
            if st.button(" Run Batch Prediction", type="primary"):
                try:
                    result_df = predict_batch(st.session_state.model_results, batch_df)
                    
                    st.success(f" Batch prediction complete! {len(result_df)} predictions made")
                    
                    # Display results
                    st.dataframe(result_df, use_container_width=True)
                    
                    # Download button
                    csv = result_df.to_csv(index=False)
                    b64 = base64.b64encode(csv.encode()).decode()
                    
                    st.download_button(
                        label=" Download Predictions CSV",
                        data=csv,
                        file_name="predictions.csv",
                        mime="text/csv",
                    )
                except Exception as e:
                    st.error(f"Batch prediction error: {str(e)}")

# 
# PAGE: BUSINESS INTELLIGENCE
# 
def show_business_intelligence_page():
    """Show business intelligence page."""
    st.title(" Business Intelligence")
    
    if st.session_state.data is None:
        st.warning(" Please upload data first!")
        return
    
    if st.session_state.target_column is None:
        st.warning(" Please select a target column first!")
        return
    
    st.info(BI_TEXT)
    
    # Generate insights
    if st.button(" Generate Business Insights", type="primary"):
        with st.spinner("Analyzing data for business insights..."):
            try:
                df = (st.session_state.engineered_data if st.session_state.engineered_data is not None 
                      else st.session_state.cleaned_data if st.session_state.cleaned_data is not None 
                      else st.session_state.data)
                
                bi_results = generate_business_insights(
                    df,
                    st.session_state.target_column,
                    st.session_state.problem_type,
                    st.session_state.model_results["results"] if st.session_state.model_results else [],
                )
                
                st.session_state.bi_results = bi_results
                
                st.success(" Insights generated!")
                st.balloons()
            except Exception as e:
                st.error(f"Error generating insights: {str(e)}")
                st.exception(e)
    
    if hasattr(st.session_state, 'bi_results') and st.session_state.bi_results:
        bi = st.session_state.bi_results
        
        # Insights
        st.subheader(" Key Insights")
        
        for i, insight in enumerate(bi["insights"], 1):
            priority_color = {"high": "", "medium": "", "low": ""}.get(insight["priority"], "⚪")
            category_icon = {
                "performance": "",
                "distribution": "",
                "data_quality": "",
                "statistics": "",
            }.get(insight["category"], "")
            
            with st.expander(f"{priority_color} {category_icon} Insight {i}: {insight['title']}"):
                st.markdown(f"**{insight['description']}**")
                
                if insight["evidence"]:
                    st.markdown("**Evidence:**")
                    for ev in insight["evidence"]:
                        st.markdown(f"- {ev}")
                
                st.caption(f"Priority: **{insight['priority']}** | Category: {insight['category']}")
        
        # Recommendations
        st.markdown("---")
        st.subheader(" Recommendations")
        
        for i, rec in enumerate(bi["recommendations"], 1):
            impact_color = {"high": "", "medium": "", "low": ""}.get(rec["impact"], "⚪")
            effort_color = {"low": "", "medium": "", "high": ""}.get(rec["effort"], "⚪")
            
            st.markdown(f"""
            ### {impact_color} {rec['title']}
            
            {rec['description']}
            
            **Impact:** {rec['impact']} | **Effort:** {rec['effort']} | **Category:** {rec['category']}
            """)
            
            if rec["evidence"]:
                st.markdown("*Evidence:*")
                for ev in rec["evidence"]:
                    st.markdown(f"- {ev}")
            
            st.markdown("---")
        
        # Questions worth investigating
        st.markdown("---")
        st.subheader(" Questions Worth Investigating")
        
        for i, question in enumerate(bi["questions"], 1):
            st.markdown(f"{i}. {question}")
        
        # Export insights
        st.markdown("---")
        st.subheader(" Export Insights")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            if st.button(" Export as JSON"):
                json_str = json.dumps(bi, indent=2)
                st.download_button("Download JSON", json_str, "insights.json", "application/json")
        
        with col2:
            if st.button(" Export as HTML"):
                html_report = generate_html_report({
                    "title": "Business Insights Report",
                    "insights": bi["insights"],
                    "recommendations": bi["recommendations"],
                    "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "dataset_name": "Analysis",
                    "rows": len(st.session_state.data),
                    "columns": len(st.session_state.data.columns),
                })
                st.download_button("Download HTML", html_report, "insights.html", "text/html")
        
        with col3:
            if st.button(" Export as Excel"):
                excel_buffer = generate_excel_report({
                    "title": "Business Insights",
                    "insights": bi["insights"],
                    "recommendations": bi["recommendations"],
                    "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                })
                st.download_button("Download Excel", excel_buffer.getvalue(), "insights.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

# 
# PAGE: REPORTS
# 
def show_reports_page():
    """Show reports page."""
    st.title(" Generate Reports")
    
    if st.session_state.data is None:
        st.warning(" Please upload data first!")
        return
    
    st.info(REPORT_TEXT)
    
    st.subheader(" Select Report Contents")
    
    col1, col2 = st.columns(2)
    
    with col1:
        include_insights = st.checkbox("Business Insights", value=True)
        include_recommendations = st.checkbox("Recommendations", value=True)
        include_model_results = st.checkbox("Model Performance", value=st.session_state.model_results is not None)
        include_feature_importance = st.checkbox("Feature Importance", value=False)
    
    with col2:
        include_data_quality = st.checkbox("Data Quality Report", value=True)
        include_column_stats = st.checkbox("Column Statistics", value=True)
        include_kpis = st.checkbox("KPIs", value=False)
    
    report_title = st.text_input("Report Title", value="ML Analysis Report")
    
    # Generate report
    if st.button(" Generate Report", type="primary"):
        with st.spinner("Generating report..."):
            try:
                # Collect report data
                report_data = {
                    "title": report_title,
                    "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "dataset_name": "ML Analysis",
                    "rows": len(st.session_state.data),
                    "columns": len(st.session_state.data.columns),
                    "missing_percentage": st.session_state.profile.get("missing_percentage", 0),
                    "duplicates": st.session_state.profile.get("duplicates", 0),
                }
                
                # Add data quality issues if selected
                if include_data_quality and st.session_state.issues:
                    report_data["issues"] = st.session_state.issues
                
                # Add column statistics if selected
                if include_column_stats and st.session_state.profile:
                    report_data["column_stats"] = st.session_state.profile.get("column_profiles", {})
                
                # Add model results if selected
                if include_model_results and st.session_state.model_results:
                    report_data["model_results"] = [
                        {k: v for k, v in r.items() if k not in ["model", "scaler"]}
                        for r in st.session_state.model_results["results"]
                    ]
                    report_data["problem_type"] = st.session_state.problem_type
                
                # Add insights if selected
                if include_insights and hasattr(st.session_state, 'bi_results'):
                    report_data["insights"] = st.session_state.bi_results["insights"]
                
                # Add recommendations if selected
                if include_recommendations and hasattr(st.session_state, 'bi_results'):
                    report_data["recommendations"] = st.session_state.bi_results["recommendations"]
                
                # Select report format
                report_format = st.selectbox(
                    "Report Format",
                    ["HTML", "Excel", "JSON", "PDF (via HTML)"],
                )
                
                st.markdown("---")
                
                if report_format == "HTML":
                    html_report = generate_html_report(report_data)
                    
                    st.download_button(
                        label=" Download HTML Report",
                        data=html_report,
                        file_name=f"{report_title.replace(' ', '_')}.html",
                        mime="text/html",
                        type="primary",
                    )
                    
                    # Preview
                    st.markdown("---")
                    st.subheader(" Report Preview")
                    st.components.v1.html(html_report[:3000], height=600)
                
                elif report_format == "Excel":
                    excel_buffer = generate_excel_report(report_data)
                    
                    st.download_button(
                        label=" Download Excel Report",
                        data=excel_buffer.getvalue(),
                        file_name=f"{report_title.replace(' ', '_')}.xlsx",
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        type="primary",
                    )
                
                elif report_format == "JSON":
                    json_str = generate_json_report(report_data)
                    
                    st.download_button(
                        label=" Download JSON Report",
                        data=json_str,
                        file_name=f"{report_title.replace(' ', '_')}.json",
                        mime="application/json",
                        type="primary",
                    )
                    
                    # Preview
                    st.markdown("---")
                    st.subheader(" JSON Preview")
                    st.code(json_str[:2000], language="json")
                
                elif report_format == "PDF (via HTML)":
                    html_report = generate_html_report(report_data)
                    
                    st.info(" Download the HTML file and open it in a browser. Then use **Ctrl+P** (or Cmd+P) to save as PDF.")
                    
                    st.download_button(
                        label=" Download HTML (convert to PDF)",
                        data=html_report,
                        file_name=f"{report_title.replace(' ', '_')}.html",
                        mime="text/html",
                        type="primary",
                    )
                
                st.success(" Report generated!")
                st.balloons()
                
            except Exception as e:
                st.error(f"Error generating report: {str(e)}")
                st.exception(e)


 
# RUN APPLICATION
 
if __name__ == "__main__":
    main()
