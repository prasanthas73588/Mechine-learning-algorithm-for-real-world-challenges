
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.preprocessing import MinMaxScaler
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)
from sklearn.svm import SVC
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.neural_network import MLPClassifier


# ============================================================
# 1. Load Dataset
# ============================================================

def load_air_quality_dataset(path: str = "AirQualityUCI.csv") -> pd.DataFrame:
    """
    Load the UCI Air Quality dataset.

    The original file is usually ';'-separated and may contain extra columns.
    This function handles both typical UCI format and a cleaned CSV.

    Args:
        path: path to the dataset file

    Returns:
        df: pandas DataFrame
    """
    # Try semicolon separator first (UCI default)
    df = pd.read_csv(path, sep=';', decimal=',')
    # Drop completely empty columns (often the last column)
    df = df.dropna(how="all", axis=1)
    return df


# ============================================================
# 2. Basic EDA (optional)
# ============================================================

def basic_eda(df: pd.DataFrame):
    print("=== BASIC EDA ===")
    print("\nFirst five rows:")
    print(df.head())
    print("\nShape:", df.shape)
    print("\nColumns:")
    print(df.columns.tolist())
    print("\nMissing values per column (raw):")
    print(df.isna().sum())


# ============================================================
# 3. Preprocessing and Target Creation
# ============================================================

def preprocess_and_create_target(df: pd.DataFrame):
    """
    Clean data, handle -200 values, create binary target.

    Target rule (you can adjust thresholds if needed):
        poor_air (1) if CO(GT) > 2.0 OR NO2(GT) > 100
        otherwise good_air (0)

    Returns:
        X: features (numpy array)
        y: labels (numpy array)
        feature_names: list of feature columns used
    """

    # Keep only numeric columns; drop Date and Time if present
    df_numeric = df.select_dtypes(include=[np.number]).copy()

    # Replace -200 (missing) with NaN
    df_numeric.replace(-200, np.nan, inplace=True)

    # Impute NaN with median of each column
    df_numeric = df_numeric.fillna(df_numeric.median())

    # Target creation – make sure required columns exist
    if "CO(GT)" not in df_numeric.columns or "NO2(GT)" not in df_numeric.columns:
        raise ValueError("Expected columns 'CO(GT)' and 'NO2(GT)' not found in dataset. "
                         "Please ensure you are using the original UCI AirQualityUCI.csv format.")

    co = df_numeric["CO(GT)"]
    no2 = df_numeric["NO2(GT)"]

    # Binary target: 1 = poor air, 0 = good air
    y = ((co > 2.0) | (no2 > 100)).astype(int)

    # Drop target-related columns if you do not want them as features
    # You can keep them if you want; here we keep all numeric inputs including pollutants.
    X = df_numeric.values
    feature_names = df_numeric.columns.tolist()

    print("\nClass distribution (0=good, 1=poor):")
    print(pd.Series(y).value_counts())

    return X, y, feature_names


# ============================================================
# 4. Train-Test Split + PCA
# ============================================================

def split_and_reduce(X, y, variance_threshold: float = 0.95):
    """
    Train-test split and PCA for dimensionality reduction.

    Returns:
        X_train_pca, X_test_pca, y_train, y_test, pca_model
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        stratify=y,
        random_state=42
    )

    print("\nTrain/Test shapes before PCA:")
    print("X_train:", X_train.shape, "X_test:", X_test.shape)

    scaler = MinMaxScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    pca = PCA(n_components=variance_threshold, svd_solver="full")
    X_train_pca = pca.fit_transform(X_train_scaled)
    X_test_pca = pca.transform(X_test_scaled)

    print("\nAfter PCA:")
    print("X_train_pca:", X_train_pca.shape, "X_test_pca:", X_test_pca.shape)
    print("Explained variance ratio (sum):", pca.explained_variance_ratio_.sum())

    return X_train_pca, X_test_pca, y_train, y_test, scaler, pca


# ============================================================
# 5. Evaluation Helper
# ============================================================

def evaluate_model(name: str, y_test, y_pred):
    """
    Compute metrics and print evaluation details.
    """
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    cm = confusion_matrix(y_test, y_pred)

    print(f"\n===== {name} =====")
    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall   : {rec:.4f}")
    print(f"F1-score : {f1:.4f}")
    print("Confusion Matrix:")
    print(cm)
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, zero_division=0))

    return {
        "Model": name,
        "Accuracy": acc,
        "Precision": prec,
        "Recall": rec,
        "F1-Score": f1,
        "ConfusionMatrix": cm
    }


# ============================================================
# 6. Model Training Functions
# ============================================================

def run_svc(X_train, X_test, y_train, y_test):
    """
    Train and evaluate Support Vector Classifier with RBF kernel using GridSearchCV.
    """
    pipe = Pipeline([
        ("clf", SVC())
    ])

    param_grid = {
        "clf__C": [0.1, 1, 10],
        "clf__gamma": [0.01, 0.1],
        "clf__kernel": ["rbf"]
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    grid = GridSearchCV(
        estimator=pipe,
        param_grid=param_grid,
        scoring="f1",
        cv=cv,
        n_jobs=-1
    )

    grid.fit(X_train, y_train)

    print("\nBest parameters for SVC:")
    print(grid.best_params_)
    print(f"Best CV F1-score: {grid.best_score_:.4f}")

    best_model = grid.best_estimator_
    y_pred = best_model.predict(X_test)

    metrics = evaluate_model("Support Vector Classifier", y_test, y_pred)
    return best_model, metrics, param_grid


def run_gradient_boosting(X_train, X_test, y_train, y_test):
    """
    Train and evaluate Gradient Boosting Classifier.
    """
    pipe = Pipeline([
        ("clf", GradientBoostingClassifier(random_state=42))
    ])

    param_grid = {
        "clf__n_estimators": [100, 200],
        "clf__max_depth": [3, 5]
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    grid = GridSearchCV(
        estimator=pipe,
        param_grid=param_grid,
        scoring="f1",
        cv=cv,
        n_jobs=-1
    )

    grid.fit(X_train, y_train)

    print("\nBest parameters for Gradient Boosting:")
    print(grid.best_params_)
    print(f"Best CV F1-score: {grid.best_score_:.4f}")

    best_model = grid.best_estimator_
    y_pred = best_model.predict(X_test)

    metrics = evaluate_model("Gradient Boosting Classifier", y_test, y_pred)
    return best_model, metrics, param_grid


def run_mlp(X_train, X_test, y_train, y_test):
    """
    Train and evaluate Multilayer Perceptron Neural Network.
    """
    pipe = Pipeline([
        ("clf", MLPClassifier(max_iter=300, random_state=42))
    ])

    param_grid = {
        "clf__hidden_layer_sizes": [(64, 32), (128, 64)],
        "clf__learning_rate_init": [0.001, 0.01]
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    grid = GridSearchCV(
        estimator=pipe,
        param_grid=param_grid,
        scoring="f1",
        cv=cv,
        n_jobs=-1
    )

    grid.fit(X_train, y_train)

    print("\nBest parameters for MLP:")
    print(grid.best_params_)
    print(f"Best CV F1-score: {grid.best_score_:.4f}")

    best_model = grid.best_estimator_
    y_pred = best_model.predict(X_test)

    metrics = evaluate_model("Multilayer Perceptron", y_test, y_pred)
    return best_model, metrics, param_grid


# ============================================================
# 7. Performance Table
# ============================================================

def build_performance_table(metrics_list):
    rows = []
    for m in metrics_list:
        rows.append({
            "Model": m["Model"],
            "Accuracy": round(m["Accuracy"], 3),
            "Precision": round(m["Precision"], 3),
            "Recall": round(m["Recall"], 3),
            "F1-Score": round(m["F1-Score"], 3)
        })
    return pd.DataFrame(rows)


# ============================================================
# 8. Main
# ============================================================

def main():
    # Step 1: Load data
    df = load_air_quality_dataset()
    print("Dataset loaded.")
    basic_eda(df)

    # Step 2: Preprocess and create target
    X, y, feature_names = preprocess_and_create_target(df)

    # Step 3: Split and dimensionality reduction
    X_train_pca, X_test_pca, y_train, y_test, scaler, pca = split_and_reduce(X, y)

    # Step 4: Train models
    svc_model, svc_metrics, svc_grid = run_svc(X_train_pca, X_test_pca, y_train, y_test)
    gbc_model, gbc_metrics, gbc_grid = run_gradient_boosting(X_train_pca, X_test_pca, y_train, y_test)
    mlp_model, mlp_metrics, mlp_grid = run_mlp(X_train_pca, X_test_pca, y_train, y_test)

    # Step 5: Performance table
    metrics_list = [svc_metrics, gbc_metrics, mlp_metrics]
    perf_table = build_performance_table(metrics_list)

    print("\n=== PERFORMANCE TABLE ===")
    print(perf_table)

    # Optional: save results to CSV
    perf_table.to_csv("air_quality_performance_results.csv", index=False)
    print("\nPerformance table saved to 'air_quality_performance_results.csv'.")


if __name__ == "__main__":
    main()

