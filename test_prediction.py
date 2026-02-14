import sys
import os

# Ensure the BACKEND directory is on the import path
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "BACKEND"))

from model.predict import predict_patient


def run_test():
    """Run a sample prediction and display the result."""

    sample_input = {
        "Age": 65,
        "Gender": "Male",
        "Symptoms": "Chest Pain",
        "Blood_Pressure": 170,
        "Heart_Rate": 115,
        "Temperature": 38.5,
        "Pre_Existing_Conditions": "Hypertension",
    }

    print("=" * 55)
    print("  AI Triage Prediction - Test Run")
    print("=" * 55)

    # ── Input ────────────────────────────────────────────
    print("\n[INPUT] Patient Input:")
    for key, value in sample_input.items():
        print(f"    {key:<28} {value}")

    # ── Predict ──────────────────────────────────────────
    result = predict_patient(sample_input)

    # ── Output ───────────────────────────────────────────
    print(f"\n{'-' * 55}")
    print("[RESULT] Prediction Result:\n")
    print(f"    Risk Level            : {result['risk_level']}")
    print(f"    Confidence            : {result['confidence'] * 100:.2f}%")
    print(f"    Recommended Department: {result['recommended_dept']}")

    print("\n[FACTORS] Top Risk Factors:")
    for rank, (feature, importance) in enumerate(result["top_risk_factors"], 1):
        bar = "#" * int(importance * 40)
        print(f"    {rank}. {feature:<24} {importance:.4f}  {bar}")

    print(f"\n{'=' * 55}")
    print("  [OK] Test completed successfully")
    print("=" * 55)


if __name__ == "__main__":
    try:
        run_test()
    except FileNotFoundError as e:
        print(f"\n[ERROR] Model files not found!\n   {e}")
        print("   >> Run  train_model.py  first to generate model artifacts.")
        sys.exit(1)
    except Exception as e:
        print(f"\n[ERROR] Prediction failed: {e}")
        sys.exit(1)
