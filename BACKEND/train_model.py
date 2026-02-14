import os
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report


# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "synthetic_patient_data.csv")
MODEL_DIR = os.path.join(BASE_DIR, "model")


def load_data(path: str) -> pd.DataFrame:
    """Load the patient dataset from CSV."""
    df = pd.read_csv(path)
    print(f"✅ Dataset loaded — {df.shape[0]} rows, {df.shape[1]} columns")
    return df


def preprocess(df: pd.DataFrame):
    """
    Drop Patient_ID, encode categorical columns, and split into
    features / target arrays.

    Returns
    -------
    X : array   – feature matrix
    y : array   – encoded target
    encoders : dict[str, LabelEncoder]
    feature_names : list[str]
    """
    df = df.drop(columns=["Patient_ID"])

    categorical_cols = ["Gender", "Symptoms", "Pre_Existing_Conditions"]
    target_col = "Risk_Level"

    encoders: dict[str, LabelEncoder] = {}

    # Encode categorical features
    for col in categorical_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        encoders[col] = le

    # Encode target
    le_target = LabelEncoder()
    df[target_col] = le_target.fit_transform(df[target_col])
    encoders[target_col] = le_target

    feature_cols = [
        "Age", "Gender", "Symptoms",
        "Blood_Pressure", "Heart_Rate",
        "Temperature", "Pre_Existing_Conditions",
    ]

    X = df[feature_cols].values
    y = df[target_col].values

    print(f"✅ Preprocessing complete — {len(feature_cols)} features")
    return X, y, encoders, feature_cols


def train(X_train, y_train) -> RandomForestClassifier:
    """Train a Random Forest Classifier."""
    model = RandomForestClassifier(n_estimators=200, random_state=42)
    model.fit(X_train, y_train)
    print("✅ Model trained (RandomForestClassifier, n_estimators=200)")
    return model


def evaluate(model, X_test, y_test, label_encoder: LabelEncoder):
    """Print accuracy and classification report."""
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    target_names = label_encoder.classes_

    print(f"\n{'='*50}")
    print(f"  Accuracy : {acc:.4f}")
    print(f"{'='*50}")
    print("\nClassification Report:\n")
    print(classification_report(y_test, y_pred, target_names=target_names))


def print_feature_importance(model, feature_names: list[str]):
    """Display feature importances ranked by weight."""
    importances = model.feature_importances_
    ranked = sorted(zip(feature_names, importances), key=lambda x: x[1], reverse=True)

    print(f"\n{'='*50}")
    print("  Feature Importances")
    print(f"{'='*50}")
    for name, score in ranked:
        bar = "█" * int(score * 40)
        print(f"  {name:<28} {score:.4f}  {bar}")
    print()


def save_artifacts(model, encoders: dict):
    """Persist the trained model and label encoders to disk."""
    os.makedirs(MODEL_DIR, exist_ok=True)

    model_path = os.path.join(MODEL_DIR, "model.pkl")
    encoders_path = os.path.join(MODEL_DIR, "encoders.pkl")

    joblib.dump(model, model_path)
    joblib.dump(encoders, encoders_path)

    print(f"✅ Model saved    → {model_path}")
    print(f"✅ Encoders saved → {encoders_path}")


def main():
    # 1. Load
    df = load_data(DATA_PATH)

    # 2. Preprocess
    X, y, encoders, feature_names = preprocess(df)

    # 3. Split (80 / 20)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"✅ Split — train: {X_train.shape[0]}, test: {X_test.shape[0]}")

    # 4. Train
    model = train(X_train, y_train)

    # 5. Evaluate
    evaluate(model, X_test, y_test, encoders["Risk_Level"])

    # 6. Feature importance
    print_feature_importance(model, feature_names)

    # 7. Save
    save_artifacts(model, encoders)


if __name__ == "__main__":
    main()
