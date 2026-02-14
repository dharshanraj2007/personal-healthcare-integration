import os
import joblib
import numpy as np

# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")
ENCODERS_PATH = os.path.join(BASE_DIR, "encoders.pkl")

# Feature order must match training
FEATURE_COLS = [
    "Age", "Gender", "Symptoms",
    "Blood_Pressure", "Heart_Rate",
    "Temperature", "Pre_Existing_Conditions",
]

# Department mapping based on dominant risk factors
DEPARTMENT_MAP = {
    "Chest Pain":      "Cardiology",
    "Breathlessness":  "Pulmonology",
    "Fever":           "General Medicine",
    "Headache":        "Neurology",
    "Injury":          "Orthopedics / Emergency",
}


def _load_artifacts():
    """Load the trained model and label encoders from disk."""
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")
    if not os.path.exists(ENCODERS_PATH):
        raise FileNotFoundError(f"Encoders file not found: {ENCODERS_PATH}")

    model = joblib.load(MODEL_PATH)
    encoders = joblib.load(ENCODERS_PATH)
    return model, encoders


def predict_patient(patient: dict) -> dict:
    """
    Predict the triage risk level for a single patient.

    Parameters
    ----------
    patient : dict
        Must contain keys: Age, Gender, Symptoms, Blood_Pressure,
        Heart_Rate, Temperature, Pre_Existing_Conditions.

    Returns
    -------
    dict with keys:
        risk_level          – "High" / "Medium" / "Low"
        confidence          – probability of predicted class (0–1)
        recommended_dept    – suggested hospital department
        top_risk_factors    – list of (feature, importance) tuples
    """
    model, encoders = _load_artifacts()

    # Encode categorical inputs
    encoded = {}
    for col in FEATURE_COLS:
        value = patient[col]
        if col in encoders and col != "Risk_Level":
            encoded[col] = encoders[col].transform([value])[0]
        else:
            encoded[col] = value

    # Build feature vector in correct order
    X = np.array([[encoded[col] for col in FEATURE_COLS]])

    # Predict
    prediction = model.predict(X)[0]
    probabilities = model.predict_proba(X)[0]
    confidence = float(np.max(probabilities))

    # Decode predicted label
    risk_level = encoders["Risk_Level"].inverse_transform([prediction])[0]

    # Recommended department
    symptom = patient.get("Symptoms", "")
    recommended_dept = DEPARTMENT_MAP.get(symptom, "General Medicine")

    # Feature importances (top factors)
    importances = model.feature_importances_
    ranked = sorted(
        zip(FEATURE_COLS, importances), key=lambda x: x[1], reverse=True
    )
    top_risk_factors = [(name, round(score, 4)) for name, score in ranked[:4]]

    return {
        "risk_level": risk_level,
        "confidence": round(confidence, 4),
        "recommended_dept": recommended_dept,
        "top_risk_factors": top_risk_factors,
    }
