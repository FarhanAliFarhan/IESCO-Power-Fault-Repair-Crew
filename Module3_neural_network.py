# ======================================================================
# File        : Module3_neural_network.py
# Project     : AI-Based Smart Operations System (IESCO Power-Fault Repair Crew)
# Module      : 3 - Neural Networks & Evaluation (Req 7, 8, 9)
# Name        : Shaheer  |  Partner: <partner name>
# Roll No     : RBSCS2258421  |  Partner roll no: <partner roll no>
# Course Code : <course code>  (Artificial Intelligence Lab, BSCS 4th, Fall-2026)
# Group Code  : <group code>
# ======================================================================
"""Trains KNN and two Keras ANNs, evaluates them, saves the best one and predicts
new records. Entry point: run_module3() (called from main.py)."""

import os
import warnings
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")     # hide TensorFlow messages
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from tensorflow import keras
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, label_binarize
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix, RocCurveDisplay)

BASE = os.path.dirname(os.path.abspath(__file__))      # paths are not machine specific
CSV_PATH = os.path.join(BASE, "CSV", "iesco_fault_dataset.csv")
MODEL_DIR = os.path.join(BASE, "models")
SEED = 42
CLASSES = ["Low", "Medium", "High"]                    # position = risk level 0 / 1 / 2
NUM = {"Affected_Customers": (1, 1200), "Voltage_Level": (11, 132),
       "Fault_Duration": (5, 300), "Road_Distance": (1, 35)}      # allowed ranges
CAT = {"Fault_Type": ["Transformer", "Cable", "Pole", "Line"],
       "Weather": ["Clear", "Rain", "Storm"], "Crew": ["Available", "Busy"]}


def prepare():
    """Load the CSV, split 80/20 (fixed seed) and preprocess. The imputer, scaler and
    encoder are fitted on the TRAINING data only."""
    if not os.path.exists(CSV_PATH):
        raise FileNotFoundError("Dataset not found. Run Module 2 first.")
    df = pd.read_csv(CSV_PATH).dropna(subset=["Risk_Level", "Repair_Time"])
    y = df["Risk_Level"].map(CLASSES.index).to_numpy()
    Xtr, Xte, ytr, yte, ttr, tte = train_test_split(
        df[list(NUM) + list(CAT)], y, df["Repair_Time"].to_numpy(),
        test_size=0.2, random_state=SEED, stratify=y)
    prep = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), list(NUM)),
        ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                              OneHotEncoder(handle_unknown="ignore", sparse_output=False)), list(CAT))])
    prep.fit(Xtr)
    return {"prep": prep, "X_test": Xte, "x_train": prep.transform(Xtr), "x_test": prep.transform(Xte),
            "y_train": ytr, "y_test": yte, "t_train": ttr, "t_test": tte}


def train_knn(d):
    """KNN classifier (k and distance tuned by cross-validation on the training data, not the
    test set) and KNN regressor for the repair time."""
    grid = GridSearchCV(KNeighborsClassifier(), {"n_neighbors": [3, 5, 7, 9],
                        "metric": ["euclidean", "manhattan"]}, cv=5).fit(d["x_train"], d["y_train"])
    print("\nKNN tuning:\n", pd.DataFrame(grid.cv_results_)[
        ["param_n_neighbors", "param_metric", "mean_test_score"]].round(3).to_string(index=False))
    p = grid.best_params_
    print("Selected:", p)
    return grid.best_estimator_, KNeighborsRegressor(p["n_neighbors"], metric=p["metric"]).fit(
        d["x_train"], d["t_train"])


def train_anns(d):
    """Two Keras ANNs (1 and 2 hidden layers) with softmax output, validation split and early
    stopping. Plots training vs validation curves and returns the better network."""
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    best = (0, None)
    for row, (name, units) in enumerate({"ANN-A (16)": [16], "ANN-B (64-32)": [64, 32]}.items()):
        keras.utils.set_random_seed(SEED)
        layers = [keras.layers.Input(shape=(d["x_train"].shape[1],))]
        layers += [keras.layers.Dense(u, activation="relu") for u in units]
        model = keras.Sequential(layers + [keras.layers.Dense(3, activation="softmax")])
        model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        stop = keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True,
                                             start_from_epoch=30)       # never before 30 epochs
        h = model.fit(d["x_train"], d["y_train"], validation_split=0.2, epochs=100,
                      verbose=0, callbacks=[stop]).history
        for col, metric in enumerate(["accuracy", "loss"]):
            axes[row][col].plot(h[metric], label="Training")
            axes[row][col].plot(h["val_" + metric], label="Validation")
            axes[row][col].set(title=f"{name}: {metric}", xlabel="Epoch")
            axes[row][col].legend()
        print(f"{name}: {len(h['loss'])} epochs, best validation accuracy {max(h['val_accuracy']):.3f}")
        best = max(best, (max(h["val_accuracy"]), model), key=lambda b: b[0])
    plt.tight_layout()
    plt.show()
    return best[1]


def evaluate(d, knn, reg, ann):
    """Metrics, confusion matrices, ROC curves and wrong predictions on the TEST set.
    Returns the name of the best model (highest macro F1)."""
    y, rows = d["y_test"], []
    y_bin = label_binarize(y, classes=[0, 1, 2])
    ax = plt.subplots(figsize=(6, 5))[1]
    for name, model in [("KNN", knn), ("ANN", ann)]:
        proba = model.predict_proba(d["x_test"]) if name == "KNN" else model.predict(d["x_test"], verbose=0)
        pred = np.argmax(proba, axis=1)
        rows.append({"Model": name, "Accuracy": accuracy_score(y, pred),
                     "Precision": precision_score(y, pred, average="macro", zero_division=0),
                     "Recall": recall_score(y, pred, average="macro", zero_division=0),
                     "Macro F1": f1_score(y, pred, average="macro", zero_division=0),
                     "ROC-AUC": roc_auc_score(y, proba, multi_class="ovr")})
        print(f"\n{name} confusion matrix (rows = true, cols = predicted {CLASSES}):\n{confusion_matrix(y, pred)}")
        RocCurveDisplay.from_predictions(y_bin.ravel(), proba.ravel(), name=name, ax=ax)
        for i in np.where(y != pred)[0][:3]:                      # wrong predictions and their effect
            effect = "agent may enter a dangerous zone" if pred[i] < y[i] else "agent takes a needless detour"
            print(f"  wrong: true {CLASSES[y[i]]}, predicted {CLASSES[pred[i]]} -> {effect}")
    ax.set_title("ROC curves (micro-average)")
    plt.show()
    table = pd.DataFrame(rows)
    print("\nModel comparison (test set):\n", table.round(3).to_string(index=False))
    t_err = d["t_test"] - reg.predict(d["x_test"])
    print(f"KNN regressor (repair time): MAE = {np.mean(np.abs(t_err)):.2f}, MSE = {np.mean(t_err ** 2):.2f}")
    best = table.sort_values("Macro F1", ascending=False).iloc[0]["Model"]
    print(f"BEST MODEL: {best} (highest macro F1, which counts the rare High-risk class fairly)")
    return best


def save_all(best, knn, ann, reg, d):
    """Save the best classifier, the preprocessor (scaler) and the regressor."""
    os.makedirs(MODEL_DIR, exist_ok=True)
    if best == "ANN":
        ann.save(os.path.join(MODEL_DIR, "ann.keras"))
    joblib.dump({"best": best, "prep": d["prep"], "reg": reg, "knn": knn if best == "KNN" else None},
                os.path.join(MODEL_DIR, "bundle.joblib"))
    print("Saved in", MODEL_DIR)


def load_all():
    """Reload the saved model (separate function). Raises FileNotFoundError if none exists."""
    path = os.path.join(MODEL_DIR, "bundle.joblib")
    if not os.path.exists(path):
        raise FileNotFoundError("No saved model found. Run Module 3 first.")
    b = joblib.load(path)
    b["model"] = keras.models.load_model(os.path.join(MODEL_DIR, "ann.keras")) if b["best"] == "ANN" else b["knn"]
    return b


def predict_proba(b, X):
    """Class probabilities of the saved model for a DataFrame of raw records."""
    x = b["prep"].transform(X)
    return np.asarray(b["model"](x, training=False)) if b["best"] == "ANN" else b["model"].predict_proba(x)


def check_record(raw):
    """Validate one user record; raises ValueError (never crashes) if a value is wrong."""
    rec = {}
    for col, options in CAT.items():
        rec[col] = str(raw[col]).strip().title()
        if rec[col] not in options:
            raise ValueError(f"{col} must be one of {options}")
    for col, (low, high) in NUM.items():
        try:
            rec[col] = float(raw[col])
        except ValueError:
            raise ValueError(f"{col} must be a number")
        if not low <= rec[col] <= high:                  # also rejects nan
            raise ValueError(f"{col} must be between {low} and {high}")
    return pd.DataFrame([rec])


def prediction_service(b=None):
    """Ask for one fault record and show the predicted class, probabilities and repair time.
    Invalid input is rejected with a message (the program never crashes)."""
    try:
        b = b or load_all()
        X = check_record({col: input(f"{col} {CAT.get(col) or NUM[col]}: ") for col in list(NUM) + list(CAT)})
    except (FileNotFoundError, ValueError, EOFError, KeyboardInterrupt) as error:
        print("Cannot predict:", error)
        return
    proba = predict_proba(b, X)[0]
    print("Predicted risk:", CLASSES[int(np.argmax(proba))], {c: round(float(p), 3) for c, p in zip(CLASSES, proba)},
          f"| repair time: {b['reg'].predict(b['prep'].transform(X))[0]:.0f} min")


def run_module3():
    """Run requirements 7, 8 and 9 in order."""
    print("=" * 50, "\nMODULE 3 - Neural Networks & Evaluation\n" + "=" * 50)
    try:
        d = prepare()
    except FileNotFoundError as error:
        print(error)
        return
    knn, reg = train_knn(d)
    ann = train_anns(d)
    best = evaluate(d, knn, reg, ann)
    save_all(best, knn, ann, reg, d)
    if input("\nPredict a new record? (y/n): ").strip().lower() == "y":
        prediction_service(load_all())                    # reload from disk and predict


if __name__ == "__main__":
    run_module3()
