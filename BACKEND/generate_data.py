import pandas as pd
import random


def generate_patient_data(num_records: int = 1000) -> pd.DataFrame:
    """Generate synthetic patient records for an AI triage system."""

    symptoms = ["Fever", "Chest Pain", "Headache", "Breathlessness", "Injury"]
    genders = ["Male", "Female"]
    conditions = ["None", "Diabetes", "Hypertension", "Heart Disease", "Asthma"]

    records = []
    for i in range(1, num_records + 1):
        age = random.randint(1, 90)
        gender = random.choice(genders)
        symptom = random.choice(symptoms)
        bp = random.randint(90, 180)
        hr = random.randint(60, 130)
        temp = round(random.uniform(36.0, 40.0), 1)
        condition = random.choice(conditions)

        # ---------- Risk-Level Logic ----------
        if bp > 160 or hr > 110 or temp > 39.0 or symptom in ("Chest Pain", "Breathlessness"):
            risk = "High"
        elif 140 <= bp <= 160 or 38.0 <= temp <= 39.0:
            risk = "Medium"
        else:
            risk = "Low"

        records.append({
            "Patient_ID": f"PID-{i:04d}",
            "Age": age,
            "Gender": gender,
            "Symptoms": symptom,
            "Blood_Pressure": bp,
            "Heart_Rate": hr,
            "Temperature": temp,
            "Pre_Existing_Conditions": condition,
            "Risk_Level": risk,
        })

    return pd.DataFrame(records)


def main():
    df = generate_patient_data(1000)

    # Print distribution summary
    print(f"Total records : {len(df)}")
    print(f"\nRisk-Level distribution:\n{df['Risk_Level'].value_counts()}")
    print(f"\nSample rows:\n{df.head()}")

    # Save to CSV
    import os
    base_dir = os.path.dirname(os.path.abspath(__file__))
    output_path = os.path.join(base_dir, "data", "synthetic_patient_data.csv")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"\n✅ Dataset saved to {output_path}")


if __name__ == "__main__":
    main()
