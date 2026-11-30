import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from agents.scribe_agent import (  # noqa: E402
    FAST_SYSTEM_PROMPT,
    SYSTEM_PROMPT,
    SOAPNote,
    _documented_medications,
    _finalize_scribe_note,
    _medication_distinctive_tokens,
)

BANNED_MEDICATION_PHRASES = (
    "continue adherence to medications",
    "continue current medications",
    "continue medications as prescribed",
    "continue all medications",
)

PATIENTS = json.loads(
    (ROOT / "data" / "synthetic" / "internist_patients.json").read_text()
)
PATIENT_IDS = [patient["patient_id"] for patient in PATIENTS]


def _note(assessment: str, plan: str) -> SOAPNote:
    return SOAPNote(
        subjective="Patient-reported symptoms.",
        objective="Vitals and findings as documented.",
        assessment=assessment,
        plan=plan,
        icd10_suggestions=[],
    )


def _dirty_plan() -> str:
    return (
        "1. Medication Prescription (Pharmacy & Insurance): "
        "Continue adherence to medications.\n"
        "2. Laboratory & Diagnostic Orders (Exam Centers):\n"
        "3. Patient Support & Guidance "
        "(Monitoring, Nutrition, Lifestyle & Precautions): "
        "Follow up in 1-2 weeks. Return if symptoms worsen."
    )


def _sections(plan: str):
    lines = plan.splitlines()
    assert len(lines) == 3
    return {
        "medication": lines[0].split(":", 1)[1],
        "diagnostic": lines[1].split(":", 1)[1],
        "support": lines[2].split(":", 1)[1],
    }


def _has_documented_conditions(patient_context: str) -> bool:
    match = re.search(r"^Conditions:\s*(.+)$", patient_context, re.MULTILINE)
    return bool(match and not re.match(r"none\b|n/?a\b", match.group(1).strip(), re.I))


@pytest.mark.parametrize("patient", PATIENTS, ids=PATIENT_IDS)
def test_plan_guarantees_for_every_synthetic_patient(patient):
    note = _note("1. Follow-up.", _dirty_plan())
    _finalize_scribe_note(
        note,
        patient["patient_context"],
        patient["chief_complaint"],
        patient.get("visit_context"),
    )

    lines = note.plan.splitlines()
    assert len(lines) == 3
    assert lines[0].startswith("1. Medication Prescription (Pharmacy & Insurance):")
    assert lines[1].startswith("2. Laboratory & Diagnostic Orders (Exam Centers):")
    assert lines[2].startswith(
        "3. Patient Support & Guidance "
        "(Monitoring, Nutrition, Lifestyle & Precautions):"
    )

    plan_lower = note.plan.lower()
    for banned in BANNED_MEDICATION_PHRASES:
        assert banned not in plan_lower

    sections = _sections(note.plan)
    med_section = sections["medication"].lower()
    documented_meds = _documented_medications(
        patient["patient_context"], patient.get("visit_context")
    )
    if documented_meds:
        for medication in documented_meds:
            tokens = _medication_distinctive_tokens(medication)
            assert tokens, medication
            assert all(token in med_section for token in tokens), medication
    else:
        assert "No medications documented in supplied context" in sections["medication"]

    lab_section = sections["diagnostic"].strip()
    assert lab_section
    assert (
        "Order " in lab_section
        or "No new laboratory or diagnostic orders indicated today" in lab_section
    )

    support_section = sections["support"]
    if _has_documented_conditions(patient["patient_context"]):
        assert any(
            label in support_section
            for label in ("Monitoring:", "Nutrition:", "Lifestyle:")
        ), patient["patient_id"]

    finalized_once = note.plan
    _finalize_scribe_note(
        note,
        patient["patient_context"],
        patient["chief_complaint"],
        patient.get("visit_context"),
    )
    assert note.plan == finalized_once


def test_vague_medication_phrases_rewritten_to_per_drug_lines():
    context = (
        "Patient: John Doe, 58-year-old male\n"
        "Conditions: Type 2 Diabetes Mellitus, Essential Hypertension\n"
        "Medications: Metformin 500mg BID, Lisinopril 10mg daily, "
        "Atorvastatin 20mg nightly\n"
        "Last Visit: BP 148/92. HbA1c 7.8%. LDL 112."
    )
    note = _note("1. Type 2 Diabetes and Hypertension — follow-up.", _dirty_plan())
    _finalize_scribe_note(note, context, "Routine follow-up", {})

    plan_lower = note.plan.lower()
    for banned in BANNED_MEDICATION_PHRASES:
        assert banned not in plan_lower

    medication = _sections(note.plan)["medication"].lower()
    assert "continue metformin 500mg bid" in medication
    assert "continue lisinopril 10mg daily" in medication
    assert "continue atorvastatin 20mg nightly" in medication
    assert medication.count("clinical reason") == 3


def test_empty_laboratory_category_gets_grounded_statement():
    note = _note(
        "1. Hypertension — controlled.",
        "1. Continue Lisinopril 10mg daily. 2. Follow up in 2 weeks.",
    )
    _finalize_scribe_note(
        note,
        "Conditions: Hypertension; Medications: Lisinopril 10mg daily",
        "Follow-up for hypertension",
        {},
    )

    lab_section = _sections(note.plan)["diagnostic"].strip()
    assert lab_section == (
        "No new laboratory or diagnostic orders indicated today "
        "based on current documentation"
    )


def test_no_medications_uses_exact_grounded_line():
    note = _note(
        "1. Hypertension — controlled.",
        "1. Continue current medications. 2. Follow up in 2 weeks.",
    )
    _finalize_scribe_note(
        note,
        "Conditions: Hypertension; Medications: None",
        "Follow-up for hypertension",
        {},
    )

    assert (
        "No medications documented in supplied context — verify medication list "
        "with the clinic"
    ) in note.plan
    assert "continue current medications" not in note.plan.lower()


@pytest.mark.parametrize(
    "context, expected",
    [
        (
            "Conditions: Heart Failure with Preserved Ejection Fraction; "
            "Medications: Furosemide 20mg daily",
            "daily weight",
        ),
        (
            "Conditions: Type 2 Diabetes; Medications: Metformin 500mg BID",
            "glucose log",
        ),
        (
            "Conditions: Hypertension; Medications: Lisinopril 10mg daily",
            "home blood pressure log",
        ),
        (
            "Conditions: Hypothyroidism; Medications: Levothyroxine 50mcg daily; "
            "HPI: fatigue",
            "symptom diary",
        ),
    ],
)
def test_generic_follow_up_is_enriched_with_condition_specific_monitoring(
    context, expected
):
    note = _note(
        "1. Chronic condition — stable.",
        "1. Follow up in 2 weeks. 2. Return if symptoms worsen.",
    )
    _finalize_scribe_note(note, context, "Routine follow-up", {})

    support = _sections(note.plan)["support"].lower()
    assert expected in support
    assert "Monitoring:" in _sections(note.plan)["support"]


def test_red_flags_match_actual_complaint_not_negated_symptoms():
    patients = {patient["patient_id"]: patient for patient in PATIENTS}

    chronic = _note("1. Follow-up.", _dirty_plan())
    patient = patients["P001"]
    _finalize_scribe_note(
        chronic,
        patient["patient_context"],
        patient["chief_complaint"],
        patient.get("visit_context"),
    )
    assert "chest discomfort" not in chronic.plan.lower()

    acute = _note("1. Acute chest pain.", _dirty_plan())
    patient = patients["P007"]
    _finalize_scribe_note(
        acute,
        patient["patient_context"],
        patient["chief_complaint"],
        patient.get("visit_context"),
    )
    assert "Seek immediate emergency care" in acute.plan
    assert "chest discomfort" in acute.plan.lower()


def test_completed_cmp_does_not_trigger_redundant_bmp_order():
    note = _note(
        "1. Hypertension — controlled.",
        "1. Continue Lisinopril 10mg daily. 2. Follow up in 2 weeks.",
    )
    _finalize_scribe_note(
        note,
        "Conditions: Hypertension; Medications: Lisinopril 10mg daily; "
        "Vitals: BP 150/94",
        "Follow-up for hypertension",
        {"additional_findings": "CMP normal."},
    )

    assert "Order BMP" not in note.plan


def test_prompts_ban_vague_medication_text_and_require_all_categories():
    for prompt in (SYSTEM_PROMPT, FAST_SYSTEM_PROMPT):
        plan = prompt[prompt.index("PLAN"):]
        assert "1." in plan[:250]
        assert "2." in plan
        assert "3." in plan
        assert (
            "Allowed actions ONLY: Continue, Adjust, Increase, Decrease, "
            "Start, Stop, Hold, Refill" in plan
        )
        assert "FORBIDDEN" in plan
        assert "CORRECT:" in plan
        assert "MUST NEVER be empty" in plan
        assert "concrete" in plan.lower()
        plan_lower = plan.lower()
        for banned in BANNED_MEDICATION_PHRASES:
            assert banned in plan_lower
        for label in (
            "Medication Prescription (Pharmacy & Insurance):",
            "Laboratory & Diagnostic Orders (Exam Centers):",
            "Patient Support & Guidance (Monitoring, Nutrition, Lifestyle & Precautions):",
        ):
            assert label in plan
        assert (
            "No new laboratory or diagnostic orders indicated today "
            "based on current documentation." in plan
        )
        assert (
            "No medications documented in supplied context — verify medication "
            "list with the clinic." in plan
        )
