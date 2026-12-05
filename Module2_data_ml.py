"""
Name: [Enter student name]
Roll Number: [Enter roll number]
Course Code: [Enter course code]
Module: 2 — Data & Machine Learning
Project: IESCO Power-Fault Repair Crew — AI-Based Smart Fault Response and Routing System

Creates reproducible synthetic IESCO fault records, performs Pandas/NumPy EDA,
leakage-safe preprocessing, validation-based KNN tuning, regression, K-Means
sector discovery and a validated new-record prediction demonstration.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.cluster import KMeans
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    ConfusionMatrixDisplay, mean_absolute_error, mean_squared_error,
    r2_score, f1_score, precision_score, recall_score, silhouette_score
)

RANDOM_STATE = 42
DATA_DIR = Path(__file__).resolve().parent / "CSV"
DATA_PATH = DATA_DIR / "iesco_fault_dataset.csv"

NUMERIC_FEATURES = ["Affected_Customers", "Voltage_Level", "Fault_Duration", "Road_Distance"]
CATEGORICAL_FEATURES = ["Fault_Type", "Weather", "Crew"]
TARGET_CLASS = "Risk_Level"
TARGET_REGRESSION = "Repair_Time"
CLUSTER_FEATURES = ["Road_Distance", "Affected_Customers"]


def generate_dataset(n_records=400, random_state=RANDOM_STATE, save_path=DATA_PATH):
    """Generate and save a reproducible, intentionally imperfect synthetic dataset."""
    if n_records < 300:
        raise ValueError("OEL requires at least 300 dataset records.")
    rng = np.random.default_rng(random_state)
    weather = rng.choice(["Clear", "Rain", "Storm"], n_records, p=[0.60, 0.25, 0.15])
    crew = rng.choice(["Available", "Busy"], n_records, p=[0.65, 0.35])
    customers = rng.integers(10, 1201, n_records)
    distance = rng.uniform(1, 35, n_records)
    duration = rng.integers(5, 301, n_records)
    voltage = rng.choice([11, 33, 132], n_records, p=[0.55, 0.30, 0.15])
    fault = rng.choice(["Transformer", "Cable", "Pole", "Line"], n_records)

    # Domain-inspired risk score; class thresholds intentionally create imbalance.
    score = customers / 400 + distance / 25 + duration / 150
    score += np.where(weather == "Storm", 1.2, np.where(weather == "Rain", 0.4, 0))
    score += np.where(crew == "Busy", 0.8, 0) + np.where(voltage == 132, 0.5, 0)
    low, high = np.quantile(score, [0.65, 0.90])
    risk = np.where(score <= low, "Low", np.where(score <= high, "Medium", "High"))

    repair_time = (25 + duration * 0.35 + distance * 2 + customers * 0.025
                   + np.where(weather == "Storm", 35, np.where(weather == "Rain", 12, 0))
                   + np.where(crew == "Busy", 20, 0)
                   + np.where(fault == "Transformer", 18, 0)
                   + rng.normal(0, 12, n_records))
    data = pd.DataFrame({
        "Fault_Type": fault, "Affected_Customers": customers,
        "Voltage_Level": voltage, "Fault_Duration": duration,
        "Weather": weather, "Road_Distance": distance,
        "Crew": crew, TARGET_CLASS: risk,
        TARGET_REGRESSION: np.maximum(repair_time, 10)
    })

    # Inject missing values and outliers as required for preprocessing practice.
    for column in ["Fault_Type", "Affected_Customers", "Weather", "Road_Distance"]:
        indexes = rng.choice(data.index, size=max(1, int(n_records * 0.02)), replace=False)
        data.loc[indexes, column] = np.nan
    data.loc[0, "Road_Distance"] = 150.0
    data.loc[1, "Affected_Customers"] = 5000
    data.loc[2, TARGET_REGRESSION] = 900.0

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(save_path, index=False)
    print(f"Dataset saved: {save_path} | Records: {len(data)}")
    print("Risk distribution:\n", data[TARGET_CLASS].value_counts())
    return data


def load_dataset(path=DATA_PATH):
    """Load a supplied compatible CSV or create the project dataset if it is absent."""
    path = Path(path)
    if not path.exists():
        return generate_dataset(save_path=path)
    data = pd.read_csv(path)
    required = set(NUMERIC_FEATURES + CATEGORICAL_FEATURES + [TARGET_CLASS, TARGET_REGRESSION])
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"CSV is missing required columns: {sorted(missing)}")
    if len(data) < 30:
        raise ValueError("Dataset is too small for a reliable train/validation/test split.")
    return data


def inspect_and_plot(data, show_plots=True):
    """Print Pandas/NumPy inspection and generate the four required EDA graphs."""
    print("\nFirst five records:\n", data.head().to_string(index=False))
    print("\nShape:", data.shape)
    print("\nData types:\n", data.dtypes)
    print("\nMissing values:\n", data.isna().sum())
    print("NumPy mean road distance:", round(float(np.nanmean(data["Road_Distance"].to_numpy())), 2))
    if not show_plots:
        return
    data[TARGET_CLASS].value_counts().reindex(["Low", "Medium", "High"], fill_value=0).plot(
        kind="bar", title="Risk Class Distribution")
    plt.xlabel("Risk class"); plt.ylabel("Records"); plt.tight_layout(); plt.show()

    data[TARGET_REGRESSION].hist(bins=20, edgecolor="black")
    plt.title("Repair Time Histogram"); plt.xlabel("Minutes"); plt.ylabel("Frequency")
    plt.tight_layout(); plt.show()

    corr = data.select_dtypes(include=np.number).corr()
    plt.figure(figsize=(7, 5))
    plt.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    plt.colorbar(label="Correlation")
    plt.xticks(range(len(corr)), corr.columns, rotation=45, ha="right")
    plt.yticks(range(len(corr)), corr.columns)
    plt.title("Numeric Feature Correlation Heatmap")
    plt.tight_layout(); plt.show()

    plt.figure()
    plt.boxplot(data["Road_Distance"].dropna())
    plt.title("Road Distance Outlier Boxplot"); plt.ylabel("Kilometres")
    plt.tight_layout(); plt.show()


def build_preprocessor(include_sector=False):
    """Create imputing, encoding and scaling steps; fit only after splitting."""
    categorical_columns = CATEGORICAL_FEATURES + (["Sector"] if include_sector else [])
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])
    return ColumnTransformer([
        ("numeric", numeric_pipe, NUMERIC_FEATURES),
        ("categorical", categorical_pipe, categorical_columns)
    ])


def split_data(data):
    """Create train, validation and untouched test partitions with fixed seed."""
    X = data[NUMERIC_FEATURES + CATEGORICAL_FEATURES].copy()
    y_class = data[TARGET_CLASS].copy()
    y_time = data[TARGET_REGRESSION].copy()

    # Keep the test set out of hyperparameter selection.
    X_train_full, X_test, y_train_full, y_test, t_train_full, t_test = train_test_split(
        X, y_class, y_time, test_size=0.20, random_state=RANDOM_STATE,
        stratify=y_class
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full, y_train_full, test_size=0.25,
        random_state=RANDOM_STATE, stratify=y_train_full
    )
    return (X_train_full, X_train, X_val, X_test,
            y_train_full, y_train, y_val, y_test, t_train_full, t_test)


def tune_knn(X_train, X_val, y_train, y_val, show_plots=True):
    """Tune required k values and metrics on validation data only."""
    prep = build_preprocessor()
    train_ready = prep.fit_transform(X_train)
    val_ready = prep.transform(X_val)
    results = []
    for metric in ("euclidean", "manhattan"):
        for k in (3, 5, 7, 9):
            if k > len(X_train):
                continue
            model = KNeighborsClassifier(n_neighbors=k, metric=metric)
            model.fit(train_ready, y_train)
            predictions = model.predict(val_ready)
            results.append({
                "k": k, "Distance": metric,
                "Validation Accuracy": accuracy_score(y_val, predictions),
                "Validation Macro F1": f1_score(y_val, predictions, average="macro",
                                                 zero_division=0)
            })
    if not results:
        raise ValueError("Not enough training records to tune KNN.")
    results_df = pd.DataFrame(results).sort_values(
        ["Validation Macro F1", "Validation Accuracy"], ascending=False
    ).reset_index(drop=True)
    best_k = int(results_df.iloc[0]["k"])
    best_metric = str(results_df.iloc[0]["Distance"])
    print("\nKNN validation tuning:\n", results_df.to_string(index=False))
    if show_plots and len(X_train) and len(results_df):
        for metric, group in results_df.groupby("Distance"):
            plt.plot(group["k"], group["Validation Accuracy"], marker="o", label=metric)
        plt.xticks([k for k in (3, 5, 7, 9) if k <= len(X_train)])
        plt.xlabel("k"); plt.ylabel("Validation accuracy")
        plt.title("KNN k vs Validation Accuracy"); plt.legend(); plt.grid(True)
        plt.tight_layout(); plt.show()
    return best_k, best_metric, results_df


def fit_iqr_bounds(training_features):
    """Learn numeric outlier caps from training data only."""
    bounds = {}
    for column in NUMERIC_FEATURES:
        q1 = training_features[column].quantile(0.25)
        q3 = training_features[column].quantile(0.75)
        iqr = q3 - q1
        bounds[column] = (q1 - 1.5 * iqr, q3 + 1.5 * iqr)
    return bounds


def apply_iqr_bounds(features, bounds):
    """Apply training-derived IQR caps without learning from validation/test data."""
    result = features.copy()
    for column, (lower, upper) in bounds.items():
        result[column] = result[column].clip(lower=lower, upper=upper)
    return result


def train_and_evaluate(data, show_plots=True):
    """Train tuned KNN classifier/regressor and evaluate once on held-out test data."""
    parts = split_data(data)
    (X_train_full, X_train, X_val, X_test,
     y_train_full, y_train, y_val, y_test, t_train_full, t_test) = parts

    # Outlier thresholds are learned from training records only and reused unchanged.
    iqr_bounds = fit_iqr_bounds(X_train_full)
    X_train_full = apply_iqr_bounds(X_train_full, iqr_bounds)
    X_train = apply_iqr_bounds(X_train, iqr_bounds)
    X_val = apply_iqr_bounds(X_val, iqr_bounds)
    X_test = apply_iqr_bounds(X_test, iqr_bounds)

    best_k, best_metric, tuning = tune_knn(
        X_train, X_val, y_train, y_val, show_plots=show_plots
    )

    # Fit preprocessing on training data only; validation/test remain unseen by fit().
    preprocessor = build_preprocessor()
    train_ready = preprocessor.fit_transform(X_train_full)
    test_ready = preprocessor.transform(X_test)

    classifier = KNeighborsClassifier(n_neighbors=best_k, metric=best_metric)
    classifier.fit(train_ready, y_train_full)
    class_predictions = classifier.predict(test_ready)
    class_accuracy = accuracy_score(y_test, class_predictions)
    print("\nKNN Classifier Accuracy:", round(class_accuracy, 4))
    print("\nClassification report:\n", classification_report(
        y_test, class_predictions, labels=["Low", "Medium", "High"], zero_division=0
    ))
    cm = confusion_matrix(y_test, class_predictions, labels=["Low", "Medium", "High"])
    print("Confusion matrix (Low, Medium, High):\n", cm)
    if show_plots:
        ConfusionMatrixDisplay(cm, display_labels=["Low", "Medium", "High"]).plot(cmap="Blues")
        plt.title("KNN Risk Classification — Test Confusion Matrix")
        plt.tight_layout(); plt.show()

    regressor = KNeighborsRegressor(n_neighbors=best_k, metric=best_metric)
    regressor.fit(train_ready, t_train_full)
    time_predictions = regressor.predict(test_ready)
    mae = mean_absolute_error(t_test, time_predictions)
    mse = mean_squared_error(t_test, time_predictions)
    rmse = float(np.sqrt(mse))
    r2 = r2_score(t_test, time_predictions)
    print("\nKNN Regressor MAE:", round(mae, 3))
    print("KNN Regressor MSE:", round(mse, 3))
    print("KNN Regressor RMSE:", round(rmse, 3))
    print("KNN Regressor R2:", round(r2, 4))

    metrics = {
        "Classifier accuracy": class_accuracy,
        "Classifier macro precision": precision_score(y_test, class_predictions,
                                                        average="macro", zero_division=0),
        "Classifier macro recall": recall_score(y_test, class_predictions,
                                                 average="macro", zero_division=0),
        "Classifier macro F1": f1_score(y_test, class_predictions,
                                        average="macro", zero_division=0),
        "Regressor MAE": mae, "Regressor MSE": mse, "Regressor RMSE": rmse,
        "Regressor R2": r2
    }
    print("\nTest metrics:\n", pd.Series(metrics).round(4).to_string())
    return {
        "preprocessor": preprocessor, "classifier": classifier,
        "regressor": regressor, "metrics": metrics, "tuning": tuning,
        "confusion_matrix": cm, "test_features": X_test,
        "test_labels": y_test, "predicted_labels": class_predictions,
        "test_times": t_test, "predicted_times": time_predictions,
        "best_k": best_k, "best_metric": best_metric,
        "iqr_bounds": iqr_bounds
    }


def discover_sectors(X_train_full, X_test, show_plots=True, iqr_bounds=None):
    """Fit K-Means on capped training locations only and assign test/new records to sectors."""
    if iqr_bounds is not None:
        X_train_full = apply_iqr_bounds(X_train_full, iqr_bounds)
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    train_values = imputer.fit_transform(X_train_full[CLUSTER_FEATURES])
    train_scaled = scaler.fit_transform(train_values)

    cluster_counts = [k for k in (2, 3, 4, 5) if k < len(train_scaled)]
    if not cluster_counts:
        raise ValueError("Not enough records for K-Means clustering.")
    silhouette_values = []
    for k in cluster_counts:
        labels = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10).fit_predict(train_scaled)
        silhouette_values.append(silhouette_score(train_scaled, labels))
    score_table = pd.DataFrame({"Clusters": cluster_counts, "Silhouette": silhouette_values})
    print("\nK-Means silhouette comparison:\n", score_table.to_string(index=False))
    selected_k = cluster_counts[int(np.argmax(silhouette_values))]
    kmeans = KMeans(n_clusters=selected_k, random_state=RANDOM_STATE, n_init=10)
    train_labels = kmeans.fit_predict(train_scaled)

    # Summaries are expressed in original units for human interpretation.
    summary = X_train_full[CLUSTER_FEATURES].copy()
    summary["Cluster"] = train_labels
    means = summary.groupby("Cluster").mean().round(2)
    print("\nSector descriptions (cluster means):\n", means.to_string())
    for cluster_id, row in means.iterrows():
        print(f"Sector {cluster_id}: average distance {row['Road_Distance']} km; "
              f"average affected customers {row['Affected_Customers']}.")

    if show_plots:
        plt.figure(figsize=(7, 5))
        plt.scatter(train_scaled[:, 0], train_scaled[:, 1], c=train_labels, cmap="viridis", alpha=0.7)
        plt.scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 1],
                    marker="X", s=180, edgecolor="black", label="Centroids")
        plt.xlabel("Scaled road distance"); plt.ylabel("Scaled affected customers")
        plt.title("K-Means Operational Sectors"); plt.legend()
        plt.tight_layout(); plt.show()

    def assign_sector(records):
        """Return a copy of records with a predicted K-Means sector label."""
        if iqr_bounds is not None:
            records = apply_iqr_bounds(records, iqr_bounds)
        values = imputer.transform(records[CLUSTER_FEATURES])
        labels = kmeans.predict(scaler.transform(values))
        result = records.copy()
        result["Sector"] = labels.astype(str)
        return result

    return {
        "imputer": imputer, "scaler": scaler, "model": kmeans,
        "train_labels": train_labels, "summary": means,
        "assign_sector": assign_sector, "selected_k": selected_k,
        "silhouette_table": score_table
    }


def predict_new_record(record, model_bundle, sector_bundle):
    """Validate one new record and return sector, risk and estimated repair time."""
    if not isinstance(record, dict):
        raise ValueError("Input record must be a dictionary.")
    required = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    missing = [key for key in required if key not in record]
    if missing:
        raise ValueError(f"Missing input fields: {missing}")
    row = pd.DataFrame([record], columns=required)

    allowed = {
        "Fault_Type": {"Transformer", "Cable", "Pole", "Line"},
        "Weather": {"Clear", "Rain", "Storm"},
        "Crew": {"Available", "Busy"}
    }
    for column, choices in allowed.items():
        value = str(row.at[0, column]).strip()
        if value not in choices:
            raise ValueError(f"{column} must be one of: {', '.join(sorted(choices))}.")
        row.at[0, column] = value

    ranges = {
        "Affected_Customers": (1, 1200),
        "Voltage_Level": (11, 132),
        "Fault_Duration": (5, 300),
        "Road_Distance": (1, 35)
    }
    for column, (minimum, maximum) in ranges.items():
        try:
            value = float(row.at[0, column])
        except (TypeError, ValueError):
            raise ValueError(f"{column} must be a numeric value.")
        if not np.isfinite(value) or not minimum <= value <= maximum:
            raise ValueError(f"{column} must be between {minimum} and {maximum}.")
        row.at[0, column] = value
    if row.at[0, "Voltage_Level"] not in (11, 33, 132):
        raise ValueError("Voltage_Level must be 11, 33 or 132.")

    row_for_prediction = apply_iqr_bounds(row, model_bundle["iqr_bounds"])
    sector_row = sector_bundle["assign_sector"](row_for_prediction)
    sector = str(sector_row["Sector"].iloc[0])
    prediction_input = row_for_prediction.copy()
    prediction_input["Sector"] = sector

    # Final risk prediction uses the required K-Means sector feature.
    sector_preprocessor = model_bundle["sector_preprocessor"]
    transformed = sector_preprocessor.transform(prediction_input)
    encoded_risk = int(model_bundle["sector_classifier"].predict(transformed)[0])
    probabilities = model_bundle["sector_classifier"].predict_proba(transformed)[0]
    label_encoder = model_bundle["sector_label_encoder"]
    risk = label_encoder.inverse_transform([encoded_risk])[0]
    probability = float(probabilities[encoded_risk])
    # Repair-time regression is trained on the original numeric/categorical features.
    preprocessor = model_bundle["preprocessor"]
    repair_time = float(model_bundle["regressor"].predict(preprocessor.transform(row_for_prediction))[0])
    return {
        "Sector": sector, "Predicted risk": risk,
        "Risk confidence": probability,
        "Estimated repair time (minutes)": max(0.0, repair_time)
    }


def run_module2(show_plots=True, demo_record=None, csv_path=DATA_PATH):
    """Execute the complete Module 2 pipeline and return trained components/results."""
    print("=" * 70, "\nMODULE 2 — DATA & MACHINE LEARNING\n", "=" * 70)
    data = load_dataset(csv_path)
    inspect_and_plot(data, show_plots=show_plots)

    (X_train_full, X_train, X_val, X_test,
     y_train_full, y_train, y_val, y_test, t_train_full, t_test) = split_data(data)
    print(f"\nSplit sizes — train: {len(X_train_full)}, validation: {len(X_val)}, test: {len(X_test)}")
    models = train_and_evaluate(data, show_plots=show_plots)
    sectors = discover_sectors(
        X_train_full, X_test, show_plots=show_plots,
        iqr_bounds=models["iqr_bounds"]
    )

    # Requirement: use learned K-Means sectors as an additional prediction feature.
    sector_train = sectors["assign_sector"](X_train_full)
    sector_test = sectors["assign_sector"](X_test)
    sector_preprocessor = build_preprocessor(include_sector=True)
    sector_train_ready = sector_preprocessor.fit_transform(sector_train)
    sector_test_ready = sector_preprocessor.transform(sector_test)
    sector_label_encoder = LabelEncoder()
    encoded_train_labels = sector_label_encoder.fit_transform(y_train_full.astype(str))
    sector_classifier = KNeighborsClassifier(
        n_neighbors=models["best_k"], metric=models["best_metric"]
    )
    sector_classifier.fit(sector_train_ready, encoded_train_labels)
    encoded_test_predictions = sector_classifier.predict(sector_test_ready)
    sector_test_predictions = sector_label_encoder.inverse_transform(encoded_test_predictions)
    sector_accuracy = accuracy_score(y_test.astype(str), sector_test_predictions)
    sector_macro_f1 = f1_score(y_test, sector_test_predictions, average="macro", zero_division=0)
    sector_macro_recall = recall_score(y_test, sector_test_predictions, average="macro", zero_division=0)
    sector_cm = confusion_matrix(y_test, sector_test_predictions, labels=["Low", "Medium", "High"])
    print("\nKNN with K-Means Sector feature — accuracy:", round(sector_accuracy, 4))
    print("Sector-feature macro recall:", round(sector_macro_recall, 4))
    print("Sector-feature macro F1:", round(sector_macro_f1, 4))
    print("Sector-feature classification report:\n", classification_report(
        y_test, sector_test_predictions, labels=["Low", "Medium", "High"], zero_division=0
    ))
    print("Sector-feature confusion matrix (Low, Medium, High):\n", sector_cm)
    if show_plots:
        ConfusionMatrixDisplay(sector_cm, display_labels=["Low", "Medium", "High"]).plot(cmap="Purples")
        plt.title("KNN with K-Means Sector — Test Confusion Matrix")
        plt.tight_layout(); plt.show()
    models["sector_preprocessor"] = sector_preprocessor
    models["sector_classifier"] = sector_classifier
    models["sector_label_encoder"] = sector_label_encoder
    models["sector_feature_accuracy"] = sector_accuracy
    models["sector_feature_macro_recall"] = sector_macro_recall
    models["sector_feature_macro_f1"] = sector_macro_f1
    models["sector_feature_confusion_matrix"] = sector_cm

    # Demonstrate a valid record and optionally accept interactive input.
    if demo_record is None:
        demo_record = {
            "Fault_Type": "Transformer", "Affected_Customers": 450,
            "Voltage_Level": 33, "Fault_Duration": 90,
            "Weather": "Rain", "Road_Distance": 12.5, "Crew": "Available"
        }
    try:
        print("\nNew-record prediction:")
        print(predict_new_record(demo_record, models, sectors))
    except ValueError as error:
        print("Invalid new-record input:", error)

    return {"data": data, "models": models, "sectors": sectors}


if __name__ == "__main__":
    try:
        run_module2()
    except (ValueError, OSError, KeyError) as error:
        print("Module 2 could not complete:", error)
