import ast
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from agents.scribe_agent import (
    FAST_SYSTEM_PROMPT,
    SOAPNote,
    SYSTEM_PROMPT,
    _finalize_scribe_note,
    _format_numbered_section,
    generate_soap_note,
)


def test_prompts_lead_assessment_and_plan_with_numbered_examples():
    for prompt in (SYSTEM_PROMPT, FAST_SYSTEM_PROMPT):
        assessment = prompt[prompt.index("ASSESSMENT"):prompt.index("PLAN")]
        plan = prompt[prompt.index("PLAN"):]
        assert "1." in assessment[:200]
        assert "2." in assessment[:1000]
        assert "1." in plan and "2." in plan and "3." in plan
        assert "suspected / rule-out" in prompt
        assert "NEVER output inline ICD code tags" in prompt or "Never inline ICD code tags" in prompt
        assert "Unexplained" in prompt
        assert "obesity" in prompt
        assert "no cardiovascular risk factors" in prompt
        for label in (
            "Medication Prescription (Pharmacy & Insurance):",
            "Laboratory & Diagnostic Orders (Exam Centers):",
            "Patient Support & Guidance (Monitoring, Nutrition, Lifestyle & Precautions):",
        ):
            assert label in plan
        assert "No new medications or tests needed" in prompt
        assert "No further lab/exam orders needed" in prompt
        assert "Not needed as no new tests ordered today" in prompt
        assert "No new medications or supplements" in prompt
        assert "No specific action" in prompt
        assert "consider ..." in prompt
        assert "Continue adherence to medications" in prompt
        assert "Continue current medications" in prompt
        assert "clinical reason" in prompt
        assert "physician verification" in prompt
        assert "Review the documented <list> result(s) with the clinic/provider" in prompt
        assert "<Condition / Problem>" in prompt
        assert (
            "<Status/Acuity: controlled, uncontrolled/elevated, "
            "worsening/acute, or suspected/rule-out>" in prompt
        )
        assert "RRR - Hypothyroidism" in prompt
        assert "HbA1c ≥ 6.5%" in prompt
        assert "hypoglycemia" in prompt
        assert "elevated troponin" in prompt
        assert "ischemic ECG" in prompt


def test_numbered_sections_are_renumbered_and_filler_removed():
    plan = (
        "1. Medications: Continue Metformin 500mg BID. "
        "2. No new medications or tests needed. "
        "3. Labs/Exams: Recheck fasting glucose in 3 months; review results with the clinic. "
        "4. Follow-up & Red Flags: Return in 3 months or sooner for severe hyperglycemia symptoms."
    )
    lines = _format_numbered_section(plan, strip_filler=True).splitlines()
    assert len(lines) == 3
    assert [line[:3] for line in lines] == ["1. ", "2. ", "3. "]
    assert "No new medications" not in "\n".join(lines)
    assert "Continue Metformin 500mg BID" in lines[0]
    assert "Follow-up & Red Flags" in lines[2]


def test_unnumbered_sentences_become_numbered_without_new_facts():
    assessment = (
        "Type 2 Diabetes — suboptimal control (HbA1c 7.8%), medication adherence is a factor. "
        "Hypertension — elevated BP 148/92, home BP log supports the finding."
    )
    assert _format_numbered_section(assessment).splitlines() == [
        "1. Type 2 Diabetes — suboptimal control (HbA1c 7.8%), medication adherence is a factor.",
        "2. Hypertension — elevated BP 148/92, home BP log supports the finding.",
    ]


def test_bullets_and_inline_numbers_are_normalized():
    assert _format_numbered_section(
        "- Continue Lisinopril 10mg daily.\n- Check blood pressure log."
    ).splitlines() == [
        "1. Continue Lisinopril 10mg daily.",
        "2. Check blood pressure log.",
    ]
    assert _format_numbered_section(
        "1. Continue Metformin 500mg BID. 2. Follow up in 3 months."
    ).splitlines() == [
        "1. Continue Metformin 500mg BID.",
        "2. Follow up in 3 months.",
    ]
    assert _format_numbered_section(
        "1. Continue medications; Monitor blood glucose; Schedule follow-up in 2 weeks."
    ).splitlines() == [
        "1. Continue medications",
        "2. Monitor blood glucose",
        "3. Schedule follow-up in 2 weeks.",
    ]
    assert _format_numbered_section(
        "1. Type 2 Diabetes Mellitus (E11.9)\n"
        "2. Hypertension (I10). The patient is managing diabetes with Metformin 500mg BID."
    ).splitlines() == [
        "1. Type 2 Diabetes Mellitus (E11.9)",
        "2. Hypertension (I10).",
        "3. The patient is managing diabetes with Metformin 500mg BID.",
    ]


def test_mdm_domain_labels_have_space_after_colon():
    source = (ROOT / "app" / "streamlit_app.py").read_text()
    node = next(
        n for n in ast.walk(ast.parse(source))
        if isinstance(n, ast.FunctionDef) and n.name == "_format_coding_domain"
    )
    namespace = {"re": re}
    exec(compile(ast.Module(body=[node], type_ignores=[]), "<fmt>", "exec"), namespace)
    fmt = namespace["_format_coding_domain"]

    cases = [
        ("Problems_Levelmoderate", "", "Problems: Moderate"),
        ("Data_Levellow", "", "Data: Low"),
        ("Risk_Levelmoderate", "", "Risk: Moderate"),
        ("Problems_Count5", "", "Problems Count: 5"),
        ("Problems_Levelmoderate", "moderate", "Problems: Moderate"),
        ("Problems_Count5", 5, "Problems Count: 5"),
    ]
    for key, value, expected in cases:
        label, shown = fmt(key, value)
        assert f"{label}{shown}" == expected


def _note(assessment: str, plan: str) -> SOAPNote:
    return SOAPNote(
        subjective="Patient-reported symptoms.",
        objective="Vitals and findings as documented.",
        assessment=assessment,
        plan=plan,
        icd10_suggestions=[],
    )


def test_finalizer_cleans_assessment_without_inventing_facts():
    note = _note(
        "1. Chest pain (code I20.9) — Unexplained severe substernal pain with "
        "diaphoresis; elevated troponin supports suspected / rule-out ACS; obesity; "
        "no cardiovascular risk factors.",
        "1. Continue Aspirin 325mg.",
    )
    _finalize_scribe_note(
        note,
        patient_context="Conditions: Hypertension, Hyperlipidemia",
        chief_complaint="Acute chest pain",
        visit_context={"additional_findings": "Troponin I: 0.18 ng/mL (elevated)"},
    )

    lines = note.assessment.splitlines()
    assert [line[:3] for line in lines] == ["1. "]
    text = note.assessment.lower()
    assert "(code" not in text and "unexplained" not in text
    assert "obesity" not in text and "no cardiovascular risk factors" not in text
    assert "chest pain" in text and "suspected / rule-out acs" in text
    assert "diaphoresis" in lines[0]


def test_finalizer_removes_filler_and_completed_test_orders():
    note = _note(
        "1. Suspected / rule-out ACS — acute chest pain with elevated troponin.",
        "1. Continue Aspirin 325mg. "
        "2. Order Troponin I and repeat ECG for chest pain. "
        "3. No new medications or tests needed. "
        "4. Cardiology consult. "
        "5. No further lab/exam orders needed. "
        "6. Follow up in 1 week.",
    )
    visit_context = {
        "chief_complaint": "Acute chest pain",
        "additional_findings": (
            "ECG: ST depression V4-V6, T wave inversions. "
            "Troponin I: 0.18 ng/mL (elevated)."
        ),
    }
    _finalize_scribe_note(
        note,
        "Conditions: Hypertension; Medications: Aspirin 325mg daily",
        "Acute chest pain",
        visit_context,
    )

    lines = note.plan.splitlines()
    assert [line[:3] for line in lines] == ["1. ", "2. ", "3. "]
    assert lines[0].startswith("1. Medication Prescription (Pharmacy & Insurance):")
    assert lines[1].startswith("2. Laboratory & Diagnostic Orders (Exam Centers):")
    assert lines[2].startswith("3. Patient Support & Guidance (")
    text = note.plan.lower()
    assert "no new medications" not in text
    assert "no further lab/exam orders needed" not in text
    assert "no specific action" not in text
    assert "order troponin" not in text and "repeat ecg" not in text
    assert "review the documented" not in text
    assert "check with the lab" not in text
    assert "follow up in 1 week" in text
    assert "emergency" in text


def test_finalizer_appends_grounded_follow_up_and_red_flags():
    note = _note(
        "1. Acute chest pain — suspected / rule-out ACS with ischemic ECG changes.",
        "1. Continue Aspirin 325mg.",
    )
    _finalize_scribe_note(
        note,
        patient_context="Medications: Aspirin 325mg daily",
        chief_complaint="Acute chest pain radiating to the left arm",
        visit_context={"hpi": "Chest pain with dyspnea for 45 minutes."},
    )
    lines = note.plan.splitlines()
    assert len(lines) == 3
    assert [line[:3] for line in lines] == ["1. ", "2. ", "3. "]
    assert "Continue Aspirin 325mg" in lines[0]
    assert "Seek immediate emergency care now; do not wait for a routine interval follow-up" in lines[2]
    assert "Follow up in 1-2 weeks" not in note.plan
    assert "Seek immediate emergency care" in lines[2]
    assert "chest discomfort" in lines[2].lower()


def test_finalizer_keeps_already_reported_tests_as_review_items():
    note = _note(
        "1. Acute chest pain — suspected / rule-out ACS with elevated troponin.",
        "1. Diagnostics: ECG and Troponin I were already documented today; "
        "review the reported results with cardiology.",
    )
    _finalize_scribe_note(
        note,
        patient_context="",
        chief_complaint="Acute chest pain",
        visit_context={
            "additional_findings": (
                "ECG: ST depression V4-V6. Troponin I: 0.18 ng/mL (elevated)."
            )
        },
    )
    lines = note.plan.splitlines()
    assert len(lines) == 3
    assert "order troponin" not in lines[1].lower()
    assert "repeat ecg" not in lines[1].lower()
    assert "review the reported results with cardiology" in lines[1]
    assert "Follow-up:" in lines[2] and "Red flags:" in lines[2]


def test_generate_soap_note_finalizes_with_visit_context(monkeypatch):
    import agents.scribe_agent as scribe

    dirty = {
        "subjective": "Chest pain for 45 minutes.",
        "objective": "ECG: ST depression. Troponin I: 0.18 ng/mL (elevated).",
        "assessment": "1. Acute chest pain (code I20.9) — Unexplained severe pain.",
        "plan": (
            "1. Order Troponin I and repeat ECG. "
            "2. No new medications or tests needed. "
            "3. Continue Aspirin 325mg."
        ),
        "icd10_suggestions": [],
    }

    class _Chain:
        steps = [None, None, type("_P", (), {"get_format_instructions": staticmethod(lambda: "{}")})()]

        def invoke(self, _payload):
            return dict(dirty)

    monkeypatch.setattr(
        scribe, "create_scribe_chain", lambda mode="fast", model_name=None: _Chain()
    )
    result = generate_soap_note(
        patient_context="Conditions: Hypertension; Medications: Aspirin 325mg daily",
        retrieved_notes="",
        chief_complaint="Acute chest pain",
        visit_context={
            "additional_findings": "ECG: ST depression. Troponin I: 0.18 ng/mL (elevated)."
        },
    )

    assert "(code" not in result.assessment.lower()
    assert "unexplained" not in result.assessment.lower()
    lines = result.plan.splitlines()
    assert len(lines) == 3
    assert lines[0].startswith("1. Medication Prescription (Pharmacy & Insurance):")
    assert lines[1].startswith("2. Laboratory & Diagnostic Orders (Exam Centers):")
    assert lines[2].startswith("3. Patient Support & Guidance (")
    assert "no new medications" not in result.plan.lower()
    assert "order troponin" not in result.plan.lower()
    assert "review the documented" not in result.plan.lower()
    assert "check with the lab" not in result.plan.lower()
    assert "Seek immediate emergency care" in result.plan


def test_finalizer_builds_three_categories_and_is_idempotent():
    context = "Conditions: Hypertension; Medications: Aspirin 325mg daily"
    visit_context = {
        "additional_findings": (
            "ECG: ST depression V4-V6. Troponin I: 0.18 ng/mL (elevated)."
        )
    }
    note = _note(
        "1. Chest pain — acute; suspected / rule-out ACS with ischemic ECG changes.",
        "1. Continue Aspirin 325mg. "
        "2. Order Troponin I and repeat ECG. "
        "3. No specific action. "
        "4. Cardiology consult. "
        "5. Follow up in 1 week.",
    )
    _finalize_scribe_note(note, context, "Acute chest pain", visit_context)

    lines = note.plan.splitlines()
    assert len(lines) == 3
    assert lines[0].startswith("1. Medication Prescription (Pharmacy & Insurance):")
    assert lines[1].startswith("2. Laboratory & Diagnostic Orders (Exam Centers):")
    assert lines[2].startswith("3. Patient Support & Guidance (")
    assert "Continue Aspirin 325mg" in lines[0]
    assert "review the documented" not in lines[1].lower()
    assert "check with the lab" not in lines[1].lower()
    assert "order troponin" not in lines[1].lower()
    assert "repeat ecg" not in lines[1].lower()
    for sub_label in ("Follow-up:", "Red flags:", "Referrals:"):
        assert sub_label in lines[2]
    assert "Seek immediate emergency care" in lines[2]
    assert "No specific action" not in note.plan

    finalized_once = note.plan
    _finalize_scribe_note(note, context, "Acute chest pain", visit_context)
    assert note.plan == finalized_once


def test_finalizer_grounds_chronic_plan_without_invented_tests():
    context = (
        "Conditions: Type 2 Diabetes; Medications: Metformin 500mg BID; "
        "Diet: low-sodium diet"
    )
    note = _note(
        "1. Type 2 Diabetes — suboptimal control (HbA1c 7.8%).",
        "1. Continue Metformin 500mg BID. "
        "2. Recheck HbA1c in 3 months. "
        "3. Monitor fasting glucose log. "
        "4. Low-sodium diet. "
        "5. Follow up in 3 months.",
    )
    _finalize_scribe_note(
        note,
        context,
        "Follow-up for diabetes",
        {"additional_findings": "HbA1c 7.8%."},
    )

    lines = note.plan.splitlines()
    assert len(lines) == 3
    assert "Continue Metformin 500mg BID" in lines[0]
    assert "recheck" not in lines[1].lower()
    assert "review the documented" not in lines[1].lower()
    assert "HbA1c" not in lines[1]
    assert "Monitoring:" in lines[2] and "Nutrition:" in lines[2]
    assert "Follow up in 3 months" in lines[2]
    assert "Red flags:" in lines[2]
    assert "CBC" not in note.plan and "TSH" not in note.plan


def test_finalizer_drops_ungrounded_meds_doses_and_diets():
    note = _note(
        "1. Hypertension — elevated BP, controlled on current therapy.",
        "1. Start Atorvastatin 80mg nightly. "
        "2. Continue Lisinopril 10mg daily. "
        "3. Start low-carb diet. "
        "4. Follow up in 2 weeks.",
    )
    _finalize_scribe_note(
        note,
        "Conditions: Hypertension; Medications: Lisinopril 10mg daily",
        "Follow-up for hypertension",
        {},
    )

    lines = note.plan.splitlines()
    assert len(lines) == 3
    assert "Continue Lisinopril 10mg daily" in lines[0]
    assert "Atorvastatin" not in note.plan and "80mg" not in note.plan
    assert "low-carb" not in note.plan
    assert "Follow up in 2 weeks" in lines[2]
    assert "Red flags:" in lines[2]
    assert "CBC" not in note.plan and "TSH" not in note.plan


def test_finalizer_preserves_clinical_reasoning_within_one_item():
    note = _note(
        "1. Type 2 Diabetes (uncontrolled): HbA1c 8.2% indicates inadequate glycemic control; "
        "medication nonadherence is a plausible contributor; complication risk is increased.",
        "1. Continue Metformin 500mg BID.",
    )
    _finalize_scribe_note(
        note,
        "Conditions: Type 2 Diabetes; Medications: Metformin 500mg BID",
        "Follow-up for diabetes",
        {"additional_findings": "HbA1c 8.2%."},
    )

    lines = note.assessment.splitlines()
    assert len(lines) == 1
    assert lines[0].startswith("1. Type 2 Diabetes (uncontrolled):")
    assert "HbA1c 8.2% indicates inadequate glycemic control" in lines[0]
    assert "medication nonadherence is a plausible contributor" in lines[0]
    assert "complication risk is increased" in lines[0]


def test_finalizer_corrects_high_hba1c_label_and_drops_hypoglycemia():
    note = _note(
        "1. Prediabetes / Hypoglycemia — HbA1c 7.8%.",
        "1. Continue Metformin 500mg BID.",
    )
    _finalize_scribe_note(
        note,
        "Conditions: Type 2 Diabetes; Medications: Metformin 500mg BID",
        "Follow-up for diabetes",
        {"additional_findings": "HbA1c 7.8%."},
    )

    text = note.assessment.lower()
    assert "prediabetes" not in text
    assert "diabetes" in text
    assert "hypoglycemia" not in text
    assert "hba1c 7.8%" in text


def test_finalizer_strips_artifact_prefix_from_assessment():
    note = _note(
        "1. RRR - Hypothyroidism — stable on Levothyroxine 50mcg daily.",
        "1. Continue Levothyroxine 50mcg daily.",
    )
    _finalize_scribe_note(
        note,
        "Conditions: Hypothyroidism; Medications: Levothyroxine 50mcg daily",
        "Follow-up for hypothyroidism",
        {},
    )

    text = note.assessment.lower()
    assert "rrr" not in text
    assert "hypothyroidism" in text
    assert "levothyroxine 50mcg daily" in text


def test_finalizer_keeps_new_order_rationale_and_drops_supplement_filler():
    context = "Conditions: Hypothyroidism; Medications: Levothyroxine 50mcg daily; HPI: fatigue"
    note = _note(
        "1. Hypothyroidism — stable with reported fatigue.",
        "1. Continue Levothyroxine 50mcg daily. "
        "2. Order TSH due to reported fatigue; review TSH result with the clinic. "
        "3. No new medications or supplements. "
        "4. Monitor fatigue. "
        "5. Follow up in 4 weeks.",
    )
    _finalize_scribe_note(note, context, "Follow-up for hypothyroidism", {})

    lines = note.plan.splitlines()
    assert len(lines) == 3
    assert "Order TSH due to reported fatigue" in lines[1]
    assert "review TSH result with the clinic" not in lines[1].lower()
    assert "supplements" not in note.plan.lower()
    assert "Follow up in 4 weeks" in lines[2]

    finalized_once = note.plan
    _finalize_scribe_note(note, context, "Follow-up for hypothyroidism", {})
    assert note.plan == finalized_once


def test_finalizer_removes_duplicate_category_and_section_prefixes():
    context = "Conditions: Hypertension; Medications: Aspirin 325mg daily"
    note = _note(
        "1. Hypertension — controlled on current therapy.",
        "1. Medication Prescription (Pharmacy & Insurance): Medication Prescription: "
        "Continue Aspirin 325mg. "
        "2. Laboratory & Diagnostic Orders (Exam Centers): "
        "Not needed as no new tests ordered today. "
        "3. Patient Support & Guidance (Monitoring, Nutrition, Lifestyle & Precautions): "
        "Monitoring: Monitor blood pressure; "
        "Red flags: Patient Support & Guidance: Seek immediate emergency care for severe symptoms. "
        "4. Follow up in 2 weeks.",
    )
    _finalize_scribe_note(note, context, "Follow-up for hypertension", {})

    lines = note.plan.splitlines()
    assert len(lines) == 3
    assert lines[0].count("Medication Prescription") == 1
    assert "Not needed as no new tests ordered today" not in note.plan
    assert lines[2].count("Patient Support & Guidance") == 1
    assert lines[2].count("Monitoring:") == 1
    assert lines[2].count("Red flags:") == 1

    finalized_once = note.plan
    _finalize_scribe_note(note, context, "Follow-up for hypertension", {})
    assert note.plan == finalized_once


def test_finalizer_uses_immediate_care_for_acute_cardiac_results():
    note = _note(
        "1. Cardiac symptom — elevated troponin with ischemic ECG changes.",
        "1. Continue Aspirin 325mg.",
    )
    _finalize_scribe_note(
        note,
        "Conditions: Hypertension; Medications: Aspirin 325mg daily",
        "Chest discomfort",
        {"hpi": "ECG shows ST depression; troponin I elevated."},
    )

    lines = note.plan.splitlines()
    assert len(lines) == 3
    assert "Seek immediate emergency care now; do not wait for a routine interval follow-up" in lines[2]
    assert "Follow up in 1-2 weeks" not in note.plan


def test_finalizer_drops_result_reviews_for_ungrounded_tests():
    note = _note(
        "1. Hypertension — controlled on current therapy.",
        "1. Continue Lisinopril 10mg daily. "
        "2. Review the CBC result from an outside lab. "
        "3. Follow up in 2 weeks.",
    )
    _finalize_scribe_note(
        note,
        "Conditions: Hypertension; Medications: Lisinopril 10mg daily",
        "Follow-up for hypertension",
        {},
    )

    assert "CBC" not in note.plan
    assert "Review the CBC" not in note.plan
    assert "Continue Lisinopril 10mg daily" in note.plan


def test_finalizer_enriches_generic_medication_summary_with_grounded_meds():
    context = (
        "Conditions: Type 2 Diabetes, Hypertension; "
        "Medications: Metformin 500mg BID, Lisinopril 10mg daily; "
        "Vitals: BP 148/92; HbA1c 7.8%."
    )
    note = _note(
        "1. Type 2 Diabetes and Hypertension — follow-up.",
        "1. Medication Prescription (Pharmacy & Insurance): Continue adherence to medications. "
        "2. Follow up in 3 months.",
    )
    _finalize_scribe_note(note, context, "Routine follow-up", {})

    lines = note.plan.splitlines()
    text = note.plan.lower()
    assert lines[0].startswith("1. Medication Prescription (Pharmacy & Insurance):")
    assert "continue adherence to medications" not in text
    assert "continue metformin 500mg bid" in text
    assert "continue lisinopril 10mg daily" in text
    assert "glycemic control" in text and "hba1c 7.8%" in text
    assert "blood pressure control" in text and "bp 148/92" in text
    assert lines[0].count("Medication Prescription") == 1

    finalized_once = note.plan
    _finalize_scribe_note(note, context, "Routine follow-up", {})
    assert note.plan == finalized_once


def test_finalizer_populates_empty_medication_category_and_no_meds_fallback():
    note = _note(
        "1. Hypertension — controlled on current therapy.",
        "1. Monitoring: Monitor blood pressure. 2. Follow up in 2 weeks.",
    )
    context = "Conditions: Hypertension; Medications: Lisinopril 10mg daily"
    _finalize_scribe_note(note, context, "Follow-up for hypertension", {})

    lines = note.plan.splitlines()
    assert lines[0].startswith("1. Medication Prescription (Pharmacy & Insurance):")
    assert "Continue Lisinopril 10mg daily" in lines[0]
    assert "blood pressure control" in lines[0].lower()

    no_meds = _note(
        "1. Hypertension — controlled.",
        "1. Monitoring: Monitor blood pressure.",
    )
    _finalize_scribe_note(no_meds, "Conditions: Hypertension", "Follow-up", {})

    assert "No medications documented in supplied context" in no_meds.plan
    assert "Continue No medications" not in no_meds.plan

    finalized_once = no_meds.plan
    _finalize_scribe_note(no_meds, "Conditions: Hypertension", "Follow-up", {})
    assert no_meds.plan == finalized_once


def test_finalizer_handles_dose_change_with_grounded_reason_and_verification():
    context = (
        "Conditions: Hypertension; Medications: Lisinopril 10mg daily; "
        "Vitals: BP 150/94."
    )
    note = _note(
        "1. Hypertension — elevated BP 150/94.",
        "1. Increase Lisinopril from 10mg daily to 20mg daily due to BP 150/94. "
        "2. Follow up in 2 weeks.",
    )
    _finalize_scribe_note(note, context, "Follow-up for hypertension", {})

    text = note.plan.lower()
    assert "change/adjust lisinopril" in text
    assert "20mg daily" in text
    assert "bp 150/94" in text
    assert "physician verification" in text
    assert text.count("physician verification") == 1

    finalized_once = note.plan
    _finalize_scribe_note(note, context, "Follow-up for hypertension", {})
    assert note.plan == finalized_once
    assert note.plan.lower().count("physician verification") == 1


def test_finalizer_adds_relevant_grounded_orders_without_review_boilerplate():
    context = (
        "Conditions: Hypothyroidism; Medications: Levothyroxine 50mcg daily; "
        "HPI: fatigue"
    )
    note = _note(
        "1. Hypothyroidism — stable with reported fatigue.",
        "1. Continue Levothyroxine 50mcg daily. 2. Follow up in 4 weeks.",
    )
    _finalize_scribe_note(note, context, "Follow-up for hypothyroidism", {})

    text = note.plan.lower()
    assert "order tsh" in text
    assert "reported symptoms and thyroid control on documented levothyroxine" in text
    assert "review the documented" not in text
    assert "check with the lab" not in text
    assert "cbc" not in text

    finalized_once = note.plan
    _finalize_scribe_note(note, context, "Follow-up for hypothyroidism", {})
    assert note.plan == finalized_once


def test_finalizer_strips_template_leakage_from_assessment():
    note = _note(
        "1. <Condition / Problem> (<Status/Acuity: uncontrolled>): "
        "<Grounded objective/HPI evidence + brief clinical reasoning: "
        "HbA1c 7.8% indicates inadequate control>.",
        "1. Continue Metformin 500mg BID.",
    )
    _finalize_scribe_note(
        note,
        "Conditions: Type 2 Diabetes; Medications: Metformin 500mg BID",
        "Follow-up for diabetes",
        {"additional_findings": "HbA1c 7.8%."},
    )

    text = note.assessment
    assert "<" not in text and ">" not in text
    assert "grounded objective" not in text.lower()
    assert "brief clinical reasoning" not in text.lower()
    assert "HbA1c 7.8% indicates inadequate control" in text


def test_finalizer_keeps_routine_follow_up_free_of_false_emergency_language():
    note = _note(
        "1. Type 2 Diabetes — stable on current therapy.",
        "1. Continue Metformin 500mg BID. "
        "2. Monitor fasting glucose. "
        "3. Follow up in 3 months.",
    )
    _finalize_scribe_note(
        note,
        "Conditions: Type 2 Diabetes; Medications: Metformin 500mg BID; HbA1c 7.8%",
        "Routine follow-up for diabetes. Patient asymptomatic.",
        {"additional_findings": "HbA1c 7.8%."},
    )

    text = note.plan.lower()
    assert "continue metformin 500mg bid" in text
    assert "follow up in 3 months" in text
    assert "emergency" not in text
    assert "immediate" not in text
