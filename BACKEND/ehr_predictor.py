import os
import re
import joblib
import numpy as np

# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model")
MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")
ENCODERS_PATH = os.path.join(BASE_DIR, "encoders.pkl")

# Feature order (must match training)
FEATURE_COLS = [
    "Age", "Gender", "Symptoms",
    "Blood_Pressure", "Heart_Rate",
    "Temperature", "Pre_Existing_Conditions",
]

# ── Keyword Lists ────────────────────────────────────────────────────────────
SYMPTOM_KEYWORDS = [
    "chest pain",
    "fever",
    "breathlessness",
    "headache",
    "injury",
]

CONDITION_KEYWORDS = [
    "diabetes",
    "hypertension",
    "heart disease",
    "asthma",
]

# ── Priority Mapping ─────────────────────────────────────────────────────────
PRIORITY_MAP = {
    "High":   "Immediate",
    "Medium": "Urgent",
    "Low":    "Normal",
}

# ── Global model cache (loaded once) ─────────────────────────────────────────
_model = None
_encoders = None


def _load_artifacts():
    """Load and cache the trained model and label encoders."""
    global _model, _encoders
    if _model is None or _encoders is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")
        if not os.path.exists(ENCODERS_PATH):
            raise FileNotFoundError(f"Encoders file not found: {ENCODERS_PATH}")
        _model = joblib.load(MODEL_PATH)
        _encoders = joblib.load(ENCODERS_PATH)
    return _model, _encoders


# ── EHR Text Extraction ─────────────────────────────────────────────────────

def extract_medical_info_from_text(text: str) -> dict:
    """
    Extract structured medical information from raw EHR/EMR text
    using rule-based keyword matching.

    Parameters
    ----------
    text : str
        Raw clinical text (discharge summary, doctor notes, etc.)

    Returns
    -------
    dict with keys: Age, Gender, Symptoms, Pre_Existing_Conditions
    """
    text_lower = text.lower()

    # ── Age ──────────────────────────────────────────────
    age = None
    age_match = re.search(r"(\d{1,3})\s*[-]?\s*years?", text_lower)
    if age_match:
        candidate = int(age_match.group(1))
        if 0 < candidate <= 120:
            age = candidate

    # ── Gender ───────────────────────────────────────────
    gender = None
    if "female" in text_lower:
        gender = "Female"
    elif "male" in text_lower:
        gender = "Male"

    # ── Symptoms ─────────────────────────────────────────
    symptom = "Unknown"
    for kw in SYMPTOM_KEYWORDS:
        if kw in text_lower:
            symptom = kw.title()
            break

    # ── Pre-existing Conditions ──────────────────────────
    condition = "None"
    for kw in CONDITION_KEYWORDS:
        if kw in text_lower:
            condition = kw.title()
            break

    return {
        "Age": age,
        "Gender": gender,
        "Symptoms": symptom,
        "Pre_Existing_Conditions": condition,
    }


# ── Combined Prediction ─────────────────────────────────────────────────────

def predict_from_ehr_and_vitals(ehr_text: str, vitals_dict: dict) -> dict:
    """
    Predict triage risk by merging EHR-extracted info with current vitals.

    Parameters
    ----------
    ehr_text : str
        Raw clinical / EHR text containing patient history.
    vitals_dict : dict
        Must contain: Blood_Pressure, Heart_Rate, Temperature.

    Returns
    -------
    dict with keys:
        risk_level       - "High" / "Medium" / "Low"
        priority         - "Immediate" / "Urgent" / "Normal"
        confidence       - float (0-1)
        top_risk_factors - list of (feature, importance) top 3
    """
    model, encoders = _load_artifacts()

    # Step 1 — Extract structured info from EHR text
    ehr_info = extract_medical_info_from_text(ehr_text)

    # Step 2 — Merge EHR info with vitals
    patient = {
        "Age":                      ehr_info.get("Age") or 50,          # default if missing
        "Gender":                   ehr_info.get("Gender") or "Male",   # default if missing
        "Symptoms":                 ehr_info["Symptoms"],
        "Blood_Pressure":           vitals_dict["Blood_Pressure"],
        "Heart_Rate":               vitals_dict["Heart_Rate"],
        "Temperature":              vitals_dict["Temperature"],
        "Pre_Existing_Conditions":  ehr_info["Pre_Existing_Conditions"],
    }

    # Step 3 — Encode categorical fields
    encoded = {}
    for col in FEATURE_COLS:
        value = patient[col]
        if col in encoders and col != "Risk_Level":
            encoded[col] = encoders[col].transform([value])[0]
        else:
            encoded[col] = value

    # Step 4 — Build feature vector and predict
    X = np.array([[encoded[col] for col in FEATURE_COLS]])

    prediction = model.predict(X)[0]
    probabilities = model.predict_proba(X)[0]
    confidence = float(np.max(probabilities))

    # Step 5 — Decode risk label
    risk_level = encoders["Risk_Level"].inverse_transform([prediction])[0]
    priority = PRIORITY_MAP.get(risk_level, "Normal")

    # Step 6 — Top 3 risk factors
    importances = model.feature_importances_
    ranked = sorted(zip(FEATURE_COLS, importances), key=lambda x: x[1], reverse=True)
    top_risk_factors = [(name, round(score, 4)) for name, score in ranked[:3]]

    return {
        "risk_level":       risk_level,
        "priority":         priority,
        "confidence":       round(confidence, 4),
        "top_risk_factors": top_risk_factors,
    }


# ── CLI Demo ─────────────────────────────────────────────────────────────────
if __name__ == "__main__":

    sample_ehr = """
    Patient is a 65-year-old male presenting with chest pain.
    History of hypertension and diabetes.
    Complains of breathlessness on exertion.
    """

    sample_vitals = {
        "Blood_Pressure": 170,
        "Heart_Rate": 115,
        "Temperature": 38.5,
    }

    print("=" * 55)
    print("  AI Triage - EHR + Vitals Prediction")
    print("=" * 55)

    # Show extracted EHR info
    ehr_info = extract_medical_info_from_text(sample_ehr)
    print("\n[EHR] Extracted from clinical text:")
    for k, v in ehr_info.items():
        print(f"    {k:<28} {v}")

    print("\n[VITALS] Current readings:")
    for k, v in sample_vitals.items():
        print(f"    {k:<28} {v}")

    # Predict
    result = predict_from_ehr_and_vitals(sample_ehr, sample_vitals)

    print(f"\n{'-' * 55}")
    print("[RESULT] Triage Prediction:\n")
    print(f"    Risk Level    : {result['risk_level']}")
    print(f"    Priority      : {result['priority']}")
    print(f"    Confidence    : {result['confidence'] * 100:.2f}%")

    print("\n[FACTORS] Top Risk Factors:")
    for rank, (feat, score) in enumerate(result["top_risk_factors"], 1):
        bar = "#" * int(score * 40)
        print(f"    {rank}. {feat:<24} {score:.4f}  {bar}")

    print(f"\n{'=' * 55}")
    print("  [OK] Prediction complete")
    print("=" * 55)
