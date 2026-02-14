import re
from PyPDF2 import PdfReader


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

GENDER_KEYWORDS = ["male", "female"]


def extract_text_from_pdf(file_path: str) -> str:
    """
    Read all pages of a PDF and return the full text as a
    single lowercase string.
    """
    reader = PdfReader(file_path)
    pages_text = []
    for page in reader.pages:
        text = page.extract_text()
        if text:
            pages_text.append(text)
    return " ".join(pages_text).lower()


def _detect_age(text: str):
    """Return age as int if a pattern like '65 years' is found."""
    match = re.search(r"(\d{1,3})\s*[-]?\s*years?", text)
    if match:
        age = int(match.group(1))
        if 0 < age <= 120:
            return age
    return None


def _detect_gender(text: str):
    """Return 'Male' or 'Female' based on keyword match."""
    # Search for 'female' first to avoid 'male' matching inside 'female'
    if "female" in text:
        return "Female"
    if "male" in text:
        return "Male"
    return None


def _detect_symptom(text: str) -> str:
    """Return the first matched symptom keyword, or 'Unknown'."""
    for symptom in SYMPTOM_KEYWORDS:
        if symptom in text:
            return symptom.title()
    return "Unknown"


def _detect_condition(text: str) -> str:
    """Return the first matched pre-existing condition, or 'None'."""
    for condition in CONDITION_KEYWORDS:
        if condition in text:
            return condition.title()
    return "None"


def extract_medical_info(file_path: str) -> dict:
    """
    Extract structured medical information from an EHR/EMR PDF
    using rule-based keyword matching.

    Parameters
    ----------
    file_path : str
        Path to the PDF file.

    Returns
    -------
    dict with keys:
        Age                     – int or None
        Gender                  – "Male" / "Female" or None
        Symptoms                – detected symptom or "Unknown"
        Pre_Existing_Conditions – detected condition or "None"
    """
    text = extract_text_from_pdf(file_path)

    return {
        "Age": _detect_age(text),
        "Gender": _detect_gender(text),
        "Symptoms": _detect_symptom(text),
        "Pre_Existing_Conditions": _detect_condition(text),
    }


# ── CLI usage ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python pdf_extractor.py <path_to_pdf>")
        sys.exit(1)

    pdf_path = sys.argv[1]
    info = extract_medical_info(pdf_path)

    print("\n" + "=" * 50)
    print("  Extracted Medical Information")
    print("=" * 50)
    for key, value in info.items():
        print(f"    {key:<28} {value}")
    print("=" * 50)
