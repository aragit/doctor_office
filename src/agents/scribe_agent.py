"""
Scribe Agent - Generates structured SOAP notes from clinical encounters.

This module provides a clinical scribe agent that produces SOAP notes with
ICD-10 suggestions using local LLMs via llama.cpp server.
"""

import logging
import re
from typing import List, Optional
from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser, StrOutputParser
from utils.llm import get_llm
from utils.config import get_model_name
from utils.llm_payload import build_model, coerce_str, extract_json_object, has_content
from utils.validation import CHIEF_COMPLAINT_CODE_HINTS
from utils.symptom_codes import phrase_present_not_negated
from agents.visit_context import get_specialty_fields, visit_context_to_prompt_block
from agents.specialty_profiles import get_specialty_profile


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

_SOAP_TEXT_FIELDS = ("subjective", "objective", "assessment", "plan")

_NUMBERED_ITEM_RE = re.compile(r"^\d+[.)]\s*")
_BULLET_ITEM_RE = re.compile(r"^[-*•]\s*")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")
_CLAUSE_SPLIT_RE = re.compile(r"\s*;\s*")
_INLINE_NUMBER_RE = re.compile(r"[ \t]+(?=\d+[.)]\s+)")
_INLINE_CODE_TAG_RE = re.compile(r"\s*\((?:code|icd[- ]?10)\s*[^)]*\)", re.IGNORECASE)
_BARE_ICD_TAG_RE = re.compile(r"\s*\([A-Z]\d{2}(?:\.\d+)?\)")
_ARTIFACT_PREFIX_RE = re.compile(r"^\s*(?:rrr|r\s*/\s*r\s*/\s*r)\s*[-–—:]\s*", re.IGNORECASE)
_HBA1C_VALUE_RE = re.compile(
    r"(?:hba1c|hemoglobin a1c|\ba1c\b)[^%\d]{0,20}(\d+(?:\.\d+)?)\s*%",
    re.IGNORECASE,
)
_PREDIABETES_RE = re.compile(r"\bprediabete(?:s|ic)\b", re.IGNORECASE)
_HYPOGLYCEMIA_RE = re.compile(r"\bhypoglycemi(?:a|c)\b", re.IGNORECASE)
_HYPOGLYCEMIA_LABEL_RE = re.compile(
    r"\s*(?:/|,|—|-)\s*hypoglycemi(?:a|c)\b"
    r"|\bhypoglycemi(?:a|c)\b\s*(?:/|,|—|-)\s*"
    r"|\bhypoglycemi(?:a|c)\b",
    re.IGNORECASE,
)
_UNEXPLAINED_PREFIX_RE = re.compile(r"\bunexplained\s+", re.IGNORECASE)
_UNEXPLAINED_SUFFIX_RE = re.compile(r",\s*unexplained\b", re.IGNORECASE)
_UNEXPLAINED_PREDICATE_RE = re.compile(r"\b(?:is|are|was|were)\s+unexplained\b", re.IGNORECASE)
_PAREN_UNEXPLAINED_RE = re.compile(r"\s*\((?:currently\s+)?unexplained\)", re.IGNORECASE)
_CV_RISK_CLAIM_RE = re.compile(r"[^.;]*\bno\s+cardiovascular\s+risk\s+factors\b[^.;]*", re.IGNORECASE)
_INVENTED_LABEL_RE = re.compile(r"\b(?:morbid\s+)?obesity\b|\bobese\b", re.IGNORECASE)
_CV_RISK_TERMS = (
    "hypertension", "htn", "hyperlipidemia", "high cholesterol", "lipid",
    "diabetes", "smoking", "smoker", "tobacco", "ckd", "chronic kidney",
)
_TEST_PATTERNS = {
    "Troponin I": r"troponin(?:\s*i)?",
    "ECG": r"(?:ecg|ekg|electrocardiogram)",
    "CBC": r"(?:cbc|complete blood count)",
    "BMP": r"(?:bmp|basic metabolic panel|metabolic panel)",
    "CMP": r"(?:cmp|comprehensive metabolic panel)",
    "creatinine": r"creatinine",
    "glucose": r"\bglucose\b",
    "HbA1c": r"(?:hba1c|hemoglobin a1c|\ba1c\b)",
    "chest X-ray": r"(?:chest x[- ]?ray|cxr)",
    "echocardiogram": r"(?:echocardiogram|\becho\b)",
    "CT scan": r"(?:ct scan|ct angiography|\bcta\b)",
    "urinalysis": r"urinalysis",
    "TSH": r"(?:tsh|thyroid stimulating hormone)",
}
_ORDER_VERB_RE = re.compile(r"\b(order|obtain|repeat|recheck|perform|request|reorder|re-order|get|serial)\b", re.IGNORECASE)
_REVIEW_VERB_RE = re.compile(r"\b(review|discuss|check|act on|follow up on|result|results|documented)\b", re.IGNORECASE)
_REVIEW_ITEM_RE = re.compile(
    r"\b(?:review|discuss|check|act\s+on|follow\s+up\s+on|results?)\b",
    re.IGNORECASE,
)
_FOLLOW_UP_RE = re.compile(
    r"\b(follow[- ]?up|return in|recheck in|next visit|as scheduled|"
    r"in \d+(?:-\d+)? (?:day|week|month|year)s?)\b",
    re.IGNORECASE,
)
_RED_FLAG_RE = re.compile(
    r"\b(red[- ]?flag|return precaution|urgent(?: care)?|"
    r"emergency(?: care| department| room)?|seek (?:immediate |urgent )?care|"
    r"go to (?:the )?ed|return (?:if|for|sooner)|immediate)\b",
    re.IGNORECASE,
)
_ACUTE_CHEST_RE = re.compile(
    r"\b(chest pain|chest discomfort|chest tightness|chest pressure|"
    r"acs|acute coronary|stemi|nstemi)\b",
    re.IGNORECASE,
)
_ACUTE_CARDIOVASCULAR_RESULT_RE = re.compile(
    r"(?:troponin[^.;]{0,40}(?:elevated|positive|high|rise)"
    r"|(?:elevated|high|positive)[^.;]{0,40}troponin"
    r"|st[- ]?(?:segment)?\s*(?:elevation|depression)"
    r"|ischemic\s+(?:ecg|ekg|changes?|electrocardiogram)"
    r"|ecg[^.;]{0,40}ischemi)",
    re.IGNORECASE,
)
_ACUTE_RESPIRATORY_RE = re.compile(
    r"\b(dyspnea|shortness of breath|respiratory distress|acute respiratory|"
    r"acute hypoxemia|respiratory failure)\b",
    re.IGNORECASE,
)
_PLAN_FILLER_PHRASES = {
    "no new medications or tests needed",
    "no new medications or tests are needed",
    "no new meds or tests needed",
    "no medication changes or tests needed",
    "no further lab/exam orders needed",
    "no further lab or exam orders needed",
    "no further labs or exams needed",
    "no further tests needed",
    "no new tests needed",
    "no new orders needed",
    "not needed as no new tests ordered today",
    "not needed because no new tests were ordered today",
    "no new tests ordered today",
    "no new medications or supplements",
    "no new meds or supplements",
    "no specific action",
    "no specific actions",
    "no specific action needed",
    "no specific plan",
    "no action needed",
}
_PLAN_FILLER_RE = re.compile(
    r"\b(?:"
    r"not\s+needed\s+(?:as|because|since)\s+(?:there\s+are\s+)?no\s+new\s+tests?"
    r"(?:\s+(?:are|were))?\s+ordered\s+today"
    r"|no\s+new\s+tests?\s+(?:(?:are|were)\s+)?ordered\s+today"
    r"|no\s+new\s+(?:medications?|meds?)\s+(?:or|and)\s+(?:supplements?|vitamins?)"
    r"|no\s+new\s+(?:medications?|meds?)(?:\s+or\s+tests?)?\s+(?:are\s+)?needed"
    r"(?:\s+(?:at\s+this\s+time|today|now))?"
    r"|no\s+new\s+tests?\s+(?:are\s+)?needed(?:\s+(?:at\s+this\s+time|today|now))?"
    r"|no\s+new\s+orders?\s+(?:are\s+)?needed(?:\s+(?:at\s+this\s+time|today|now))?"
    r"|no\s+(?:medication\s+changes?|meds?)\s+or\s+tests?\s+(?:are\s+)?needed"
    r"|no\s+further\s+lab\s*(?:/|\s+or\s+)\s*exam\s+orders?\s+(?:are\s+)?needed"
    r"|no\s+further\s+(?:labs?|exams?|tests?|orders?|testing)"
    r"(?:\s+(?:or|and)\s+(?:labs?|exams?|tests?|orders?))?\s+(?:are\s+)?needed"
    r"|no\s+additional\s+tests?\s+(?:are\s+)?needed"
    r"|no\s+specific\s+(?:action|actions|plan|intervention)(?:\s+needed)?"
    r"|no\s+action\s+needed"
    r")\b",
    re.IGNORECASE,
)
_CONSIDER_CLAUSE_RE = re.compile(r"(?:^|;\s*)\s*consider\b[^;.]*\.?", re.IGNORECASE)
_BARE_PLAN_LABELS = {
    "medications", "medication prescription", "pharmacy", "pharmacy & insurance",
    "diagnostics", "diagnostic orders", "laboratory & diagnostic orders",
    "labs", "exams", "plan", "orders", "patient support & guidance",
}

_PLAN_CATEGORY_LABELS = (
    "Medication Prescription (Pharmacy & Insurance)",
    "Laboratory & Diagnostic Orders (Exam Centers)",
    "Patient Support & Guidance (Monitoring, Nutrition, Lifestyle & Precautions)",
)
_PLAN_CATEGORY_KEYS = ("medication", "diagnostic", "support")
_CANONICAL_CATEGORY_RE = re.compile(
    r"^("
    + r"|".join(re.escape(label) for label in _PLAN_CATEGORY_LABELS)
    + r")\s*:\s*",
    re.IGNORECASE,
)
_LEGACY_PLAN_LABEL_RE = re.compile(
    r"^\s*(?:medication(?:\s+prescription)?|pharmacy(?:\s*&\s*insurance)?|"
    r"laboratory(?:\s*&\s*diagnostic)?(?:\s+orders?)?|"
    r"diagnostic(?:\s+orders?)?|diagnostics?(?:/labs?)?(?:/imaging)?|labs?/exams?|"
    r"patient\s+support(?:\s*&\s*guidance)?|"
    r"monitoring/lifestyle/(?:referrals?|precautions?)|"
    r"follow[- ]?up\s*&\s*red\s*flags?)\s*:\s*",
    re.IGNORECASE,
)
_SUPPORT_LABELS = ("Monitoring", "Nutrition", "Lifestyle", "Follow-up", "Red flags", "Referrals")
_SUPPORT_LABEL_RE = re.compile(
    r"^\s*(?:" + r"|".join(label.rstrip("s") for label in _SUPPORT_LABELS)
    + r"|Other)s?\s*:\s*",
    re.IGNORECASE,
)
_MONITORING_RE = re.compile(
    r"\b(?:monitor|monitoring|home|log|diary|vital|blood pressure|bp|weight|temperature|"
    r"glucose|symptom|symptoms|check)\b", re.IGNORECASE,
)
_NUTRITION_RE = re.compile(
    r"\b(?:diet|dietary|nutrition|foods?|sodium|salt|carb(?:ohydrate)?s?|calories?|"
    r"low[- ]fat|low[- ]sodium|hydration|fluids?|sugar|sugary|fiber|refined)\b",
    re.IGNORECASE,
)
_DIET_RE = re.compile(
    r"\b(?:low[- ]?(?:carb|carbohydrate|fat|sodium|cholesterol|sugar)|"
    r"keto(?:genic)?|vegan|vegetarian|gluten[- ]free|paleo|mediterranean|dash)\b",
    re.IGNORECASE,
)
_LIFESTYLE_RE = re.compile(
    r"\b(?:exercise|activity|smoking|smoke|tobacco|alcohol|sleep|stress|"
    r"physical|weight loss|relaxation)\b", re.IGNORECASE,
)
_REFERRAL_RE = re.compile(r"\b(?:refer|referral|consult|specialist|cardiology)\b", re.IGNORECASE)
_MEDICATION_NAME_RE = re.compile(
    r"\b(?:[a-z][a-z-]*(?:cillin|pril|sartan|statin|formin|olol|azole|mycin|cycline|"
    r"zepam|pine|idine|asone|prazole|tidine|gliflozin|glutide|afil|profen)|"
    r"aspirin|insulin|acetaminophen|metformin|lisinopril|atorvastatin|amlodipine|"
    r"furosemide|prednisone|albuterol|nitroglycerin|levothyroxine|warfarin|"
    r"clopidogrel|digoxin|gabapentin|omeprazole|losartan|hydrochlorothiazide|"
    r"glipizide|glyburide|sitagliptin|empagliflozin|dulaglutide|semaglutide|"
    r"montelukast|fluticasone|cetirizine|loratadine|hctz|nsaid)\b",
    re.IGNORECASE,
)
_MED_ACTION_RE = re.compile(
    r"\b(?:continue|start|restart|change|adjust|titrate|increase|decrease|stop|hold|"
    r"discontinue|prescribe|refill|switch|modify)\s+(?:the\s+)?([A-Za-z][A-Za-z0-9-]*)",
    re.IGNORECASE,
)
_DOSE_RE = re.compile(r"\b\d+(?:\.\d+)?\s*(?:mg|mcg|µg|g|units?|ml)\b", re.IGNORECASE)
_DIAGNOSTIC_RE = re.compile(
    r"\b(?:labs?|laboratory|imaging|x[- ]?ray|cxr|ct scan|cta|mri|ultrasound|"
    r"echocardiogram|echo|ecg|ekg|electrocardiogram|cultures?|troponin|hba1c|"
    r"a1c|glucose|creatinine|cbc|bmp|tsh|urinalysis|panel|scan|results?|"
    r"orders?|obtain|repeat|perform|diagnostic)\b",
    re.IGNORECASE,
)
_ANGLE_PLACEHOLDER_RE = re.compile(
    r"<\s*(?:Condition\s*/\s*Problem|Status\s*/\s*Acuity(?:\s*:[^<>]*)?|"
    r"SYMPTOM|VITALS\s+AS\s+GIVEN|EXAM\s+AS\s+GIVEN|TESTS\s+AS\s+GIVEN|list)\s*>",
    re.IGNORECASE,
)
_TEMPLATE_LEAK_RE = re.compile(
    r"(?:\+\s*)?\b(?:"
    r"grounded\s+objective\s*/\s*hpi\s+evidence"
    r"|brief\s+clinical\s+reasoning"
    r"|risk\s+implication\s+from\s+supplied\s+context"
    r"|repeat\s+the\s+same\s+structure"
    r"|status\s*/\s*acuity"
    r"|condition\s*/\s*problem"
    r"|for\s+unconfirmed\s+acute\s+problems"
    r")\b\s*:?\s*",
    re.IGNORECASE,
)
_MEDICATION_FIELD_RE = re.compile(
    r"(?:^|[;\n])\s*(?:(?:current|active|home|regular|daily)\s+)?"
    r"(?:medications?|meds?|medication\s+list)\s*:\s*([^;\n]+)",
    re.IGNORECASE,
)
_NULL_MEDICATION_TOKENS = {
    "none", "n/a", "na", "unknown", "-", "no medications", "no current medications",
}
_NO_MEDICATIONS_DOCUMENTED_LINE = (
    "No medications documented in supplied context — verify medication list with the clinic."
)
_NO_NEW_LABORATORY_LINE = (
    "No new laboratory or diagnostic orders indicated today based on current documentation."
)
_NO_NEW_LABORATORY_ROUTINE_LINE = (
    "No new laboratory or diagnostic orders indicated today; continue routine monitoring as previously scheduled."
)
_GENERIC_MEDICATION_SUMMARY_RE = re.compile(
    r"^\s*(?:continue|stay\s+on|keep|maintain|resume)?\s*"
    r"(?:adherence\s+to\s+)?(?:current|all|the|existing)?\s*"
    r"(?:medications?|meds?|medication\s+adherence|regimen)\b",
    re.IGNORECASE,
)
_BANNED_MEDICATION_PHRASE_RE = re.compile(
    r"\b(?:continue|maintain|stay\s+on|keep\s+taking|resume)\s+"
    r"(?:adherence\s+to\s+|all\s+|the\s+|current\s+|existing\s+|regular\s+|your\s+|home\s+)*"
    r"(?:current\s+|all\s+|existing\s+|the\s+|regular\s+)*"
    r"(?:medications?|meds?|medication\s+adherence|regimen|medication\s+regimen)"
    r"(?:\s+(?:as\s+prescribed|as\s+directed|per\s+prescription|and\s+supplements?|"
    r"or\s+supplements?))?\b",
    re.IGNORECASE,
)
_MED_CHANGE_RE = re.compile(
    r"\b(?:change|adjust|titrate|increase|decrease|reduce|modify|switch)\b",
    re.IGNORECASE,
)
_CLINICAL_REASON_RE = re.compile(
    r"\b(?:clinical\s+reason|reason|because|due\s+to|given|per\s+(?:chart|documented)|"
    r"to\s+(?:maintain|control|monitor|evaluate)|for\s+(?:glycemic|blood\s+pressure|"
    r"thyroid|lipid|diabetes|hypertension|hypothyroidism|asthma|copd|documented))\b",
    re.IGNORECASE,
)
_REVIEW_BOILERPLATE_RE = re.compile(
    r"^\s*(?:review|check\s+with\s+the\s+lab)[^;]{0,140}\bresult(?:\(s\)|s)?\s+"
    r"with\s+(?:the\s+)?(?:clinic|lab|provider)",
    re.IGNORECASE,
)
_BP_VALUE_RE = re.compile(
    r"\b(?:BP|blood\s+pressure)\s*[:=]?\s*(\d{2,3}\s*/\s*\d{2,3})\b",
    re.IGNORECASE,
)
_SCHEDULE_RE = re.compile(
    r"\b(?:BID|TID|QID|QD|QHS|PRN|daily|nightly|weekly|twice\s+daily|"
    r"three\s+times\s+daily|as\s+needed|q\d+h)\b",
    re.IGNORECASE,
)


def _context_text(patient_context="", chief_complaint="", visit_context=None) -> str:
    parts = [str(patient_context or ""), str(chief_complaint or "")]
    if isinstance(visit_context, dict):
        for key, value in visit_context.items():
            if key == "specialty_fields" and isinstance(value, dict):
                parts.extend(str(item) for item in value.values() if item)
            elif value:
                parts.append(str(value))
    elif visit_context:
        parts.append(str(visit_context))
    return "\n".join(part for part in parts if part)


def _has_cardiovascular_risk(context_text: str) -> bool:
    lower = str(context_text or "").lower()
    return any(term in lower for term in _CV_RISK_TERMS)


def _hba1c_values(text: str) -> List[float]:
    return [float(value) for value in _HBA1C_VALUE_RE.findall(str(text or ""))]


def _strip_assessment_noise(text: str, context_text: str = "") -> str:
    cleaned = str(text or "")
    cleaned = _ARTIFACT_PREFIX_RE.sub("", cleaned)
    cleaned = _ANGLE_PLACEHOLDER_RE.sub("", cleaned)
    cleaned = _TEMPLATE_LEAK_RE.sub("", cleaned)
    cleaned = re.sub(r"<\s*([^<>]{1,160}?)\s*>", r"\1", cleaned)
    cleaned = _INLINE_CODE_TAG_RE.sub("", cleaned)
    cleaned = _BARE_ICD_TAG_RE.sub("", cleaned)
    cleaned = _PAREN_UNEXPLAINED_RE.sub("", cleaned)
    cleaned = _UNEXPLAINED_SUFFIX_RE.sub("", cleaned)
    cleaned = _UNEXPLAINED_PREDICATE_RE.sub("", cleaned)
    cleaned = _UNEXPLAINED_PREFIX_RE.sub("", cleaned)
    if _has_cardiovascular_risk(context_text):
        cleaned = _CV_RISK_CLAIM_RE.sub("", cleaned)
    if _INVENTED_LABEL_RE.search(cleaned) and not _INVENTED_LABEL_RE.search(context_text):
        cleaned = "; ".join(
            clause.strip() for clause in _CLAUSE_SPLIT_RE.split(cleaned)
            if clause.strip() and not _INVENTED_LABEL_RE.search(clause)
        )
    item_values = _hba1c_values(cleaned)
    if (
        _hba1c_values(context_text)
        and max(_hba1c_values(context_text)) >= 6.5
        and (not item_values or max(item_values) >= 6.5)
    ):
        cleaned = _PREDIABETES_RE.sub(
            lambda match: "Diabetes" if match.group(0)[:1].isupper() else "diabetes",
            cleaned,
        )
        if _HYPOGLYCEMIA_RE.search(cleaned) and not _HYPOGLYCEMIA_RE.search(context_text):
            cleaned = _HYPOGLYCEMIA_LABEL_RE.sub("", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned)
    cleaned = re.sub(r"\s*\d+[.)]\s*$", "", cleaned)
    cleaned = re.sub(r"\.{2,}", ".", cleaned)
    return cleaned.strip(" ;,.")


def _reported_findings_text(visit_context=None) -> str:
    """Only tests in reported-findings fields count as already completed."""
    if isinstance(visit_context, dict):
        parts = [str(visit_context.get("additional_findings") or "")]
        fields = visit_context.get("specialty_fields")
        if isinstance(fields, dict):
            for key, value in fields.items():
                if value:
                    parts.append(f"{key} {value}")
        return "\n".join(part for part in parts if part.strip())
    text = str(visit_context or "")
    if not text.strip():
        return ""
    result_cue = re.search(
        r"\b(?:results?|reported|showed|shows|documented|elevated|normal|abnormal|negative|positive)\b"
        r"|[:=]\s*\d",
        text,
        re.IGNORECASE,
    )
    return text if result_cue else ""


def _completed_test_names(visit_context=None) -> List[str]:
    text = _reported_findings_text(visit_context)
    return [
        name for name, pattern in _TEST_PATTERNS.items()
        if re.search(pattern, text, re.IGNORECASE)
    ]


def _split_item(item: str, split_clauses: bool = False) -> List[str]:
    splitters = (_CLAUSE_SPLIT_RE, _SENTENCE_SPLIT_RE) if split_clauses else (_SENTENCE_SPLIT_RE,)
    for splitter in splitters:
        parts = [part.strip() for part in splitter.split(item) if part.strip()]
        if len(parts) > 1:
            return parts
    return [item]


def _extract_numbered_items(
    text: str,
    split_clauses: bool = False,
    preserve_reasoning: bool = False,
) -> List[str]:
    raw = str(text or "").strip()
    if not raw:
        return []
    raw = _INLINE_NUMBER_RE.sub("\n", raw)
    items: List[str] = []
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        match = _NUMBERED_ITEM_RE.match(line) or _BULLET_ITEM_RE.match(line)
        if match:
            line = line[match.end():].strip()
        if line:
            items.append(line)
    if preserve_reasoning:
        if len(items) == 1:
            return _split_item(items[0], split_clauses=False)
        return items
    if len(items) == 1:
        return _split_item(items[0], split_clauses=True or split_clauses)
    return [
        part for item in items
        for part in _split_item(item, split_clauses=split_clauses)
    ]


def _is_plan_filler(item: str) -> bool:
    text = re.sub(r"^(there are|there is)\s+", "", item.strip().lower())
    text = text.rstrip(". ")
    return (
        text in _PLAN_FILLER_PHRASES
        or text.startswith("consider ")
        or bool(_PLAN_FILLER_RE.search(text))
    )


def _is_bare_plan_label(text: str) -> bool:
    stripped = text.strip().rstrip(":. ")
    return stripped.lower() in _BARE_PLAN_LABELS


def _split_filler_parts(item: str) -> List[str]:
    parts: List[str] = []
    for sentence in _SENTENCE_SPLIT_RE.split(str(item or "")):
        parts.extend(_CLAUSE_SPLIT_RE.split(sentence))
    return [part.strip() for part in parts if part.strip()]


def _remove_plan_filler(items: List[str]) -> List[str]:
    kept: list[str] = []
    for item in items:
        parts = _split_filler_parts(item)
        if not parts:
            continue
        cleaned_parts = []
        for part in parts:
            part = _CONSIDER_CLAUSE_RE.sub("", part).strip(" ;,:")
            if not part or _is_plan_filler(part):
                continue
            if _PLAN_FILLER_RE.search(part):
                part = _PLAN_FILLER_RE.sub("", part).strip(" ;,:")
            if part:
                cleaned_parts.append(part)
        cleaned = "; ".join(cleaned_parts)
        if cleaned and not _is_bare_plan_label(cleaned):
            kept.append(cleaned)
    return kept


def _tests_in_item(item: str, names=None) -> List[str]:
    patterns = names if names is not None else _TEST_PATTERNS
    lower = str(item or "").lower()
    return [
        name for name, pattern in patterns.items()
        if re.search(pattern, lower, re.IGNORECASE)
    ]


def _remove_completed_test_orders(items: List[str], completed_tests: List[str]) -> List[str]:
    completed = {name: _TEST_PATTERNS[name] for name in completed_tests}
    kept: list[str] = []
    for item in items:
        if not (_tests_in_item(item, completed) and _ORDER_VERB_RE.search(item)):
            kept.append(item)
            continue
        remaining = [
            clause for clause in _split_item(item, split_clauses=True)
            if not (_tests_in_item(clause, completed) and _ORDER_VERB_RE.search(clause))
        ]
        if remaining:
            kept.append("; ".join(remaining))
    return kept


def _has_review_for_tests(items: List[str], targets) -> bool:
    for item in items:
        if not _REVIEW_VERB_RE.search(item):
            continue
        if _tests_in_item(item, targets):
            return True
    return False


def _remove_ungrounded_reviews(items, allowed_tests) -> list:
    allowed = set(allowed_tests)
    kept: list = []
    for item in items:
        if not _REVIEW_VERB_RE.search(item):
            kept.append(item)
            continue
        ungrounded = [name for name in _tests_in_item(item) if name not in allowed]
        if not ungrounded:
            kept.append(item)
            continue
        patterns = {name: _TEST_PATTERNS[name] for name in ungrounded}
        remaining = [
            clause for clause in _split_item(item, split_clauses=True)
            if not _tests_in_item(clause, patterns)
        ]
        kept.append("; ".join(remaining))
    return kept


def _ordered_tests(items: List[str], completed_tests: List[str]) -> List[str]:
    found: List[str] = []
    for item in items:
        if not _ORDER_VERB_RE.search(item):
            continue
        for name in _tests_in_item(item):
            if name not in completed_tests and name not in found:
                found.append(name)
    return found


def _has_follow_up(items: List[str]) -> bool:
    return any(_FOLLOW_UP_RE.search(item) for item in items)


def _has_red_flags(items: List[str]) -> bool:
    return any(_RED_FLAG_RE.search(item) for item in items)


def _is_no_medications_documented_line(text: str) -> bool:
    normalized = re.sub(r"\s+", " ", str(text or "")).strip().rstrip(".").lower()
    return normalized.startswith("no medications documented in supplied context")


def _scrub_banned_medication_phrases(
    items: list[str], documented_meds: list[str] | None = None
) -> list[str]:
    """Remove vague continuation phrases while preserving any concrete content.

    Only reformats text already generated; it never adds a medication, dose, or
    diagnosis. A clause that contains a real drug name/dose after the vague
    phrase is kept (with the vague prefix removed) so per-drug content survives.
    """
    meds = list(documented_meds or [])
    scrubbed: list[str] = []
    for item in items:
        kept_clauses: list[str] = []
        for clause in _split_filler_parts(item):
            if not _BANNED_MEDICATION_PHRASE_RE.search(clause):
                kept_clauses.append(clause)
                continue
            cleaned = _BANNED_MEDICATION_PHRASE_RE.sub("", clause)
            cleaned = re.sub(r"^\s*(?:and|or|,|;|:|-|—)\s*", "", cleaned)
            cleaned = cleaned.strip(" ;,:.-")
            if not cleaned:
                continue
            has_drug = bool(
                _medication_names_in_item(cleaned)
                or _DOSE_RE.search(cleaned)
                or any(_item_mentions_medication(cleaned, med) for med in meds)
            )
            has_support = bool(
                _MONITORING_RE.search(cleaned)
                or _NUTRITION_RE.search(cleaned)
                or _LIFESTYLE_RE.search(cleaned)
                or _REFERRAL_RE.search(cleaned)
                or _FOLLOW_UP_RE.search(cleaned)
            )
            if has_drug:
                if not re.match(
                    r"^(?:continue|adjust|increase|decrease|start|stop|hold|refill|change)\b",
                    cleaned,
                    re.IGNORECASE,
                ):
                    cleaned = f"Continue {cleaned}"
                kept_clauses.append(cleaned)
            elif has_support:
                kept_clauses.append(cleaned)
        if kept_clauses:
            scrubbed.append("; ".join(dict.fromkeys(kept_clauses)))
    return scrubbed


def _concrete_support_labels(items: list[str]) -> set:
    labels: set = set()
    for item in items:
        for clause in _split_item(str(item or ""), split_clauses=True):
            clause = clause.strip()
            if not clause:
                continue
            if _FOLLOW_UP_RE.search(clause) or _RED_FLAG_RE.search(clause):
                continue
            if _MONITORING_RE.search(clause):
                labels.add("Monitoring")
            if _NUTRITION_RE.search(clause):
                labels.add("Nutrition")
            if _LIFESTYLE_RE.search(clause):
                labels.add("Lifestyle")
    return labels


def _has_active_or_former_smoking(text: str) -> bool:
    lower = str(text or "").lower()
    for match in re.finditer(r"\bsmok(?:er|ing)\b|\btobacco\b", lower):
        prefix = lower[max(0, match.start() - 12):match.start()]
        if any(
            negated in prefix
            for negated in ("non-", "non ", "never ", "denies ", "deny ", "no ", "not ")
        ):
            continue
        return True
    return False


def _concrete_support_additions(
    context_text: str,
    assessment_text: str = "",
    existing_items: list[str] | None = None,
) -> list[str]:
    """Return conservative, chart-grounded Monitoring/Nutrition/Lifestyle lines.

    The goal is only to ensure the support category is not pure boilerplate.
    Conditions come from the supplied context/assessment; no new diagnosis,
    medication, dose, or test is introduced.
    """
    existing = list(existing_items or [])
    labels = _concrete_support_labels(existing)
    combined = f"{context_text or ''}\n{assessment_text or ''}"
    lower = combined.lower()

    def present(pattern: str) -> bool:
        for match in re.finditer(pattern, lower, re.IGNORECASE):
            prefix = lower[max(0, match.start() - 18):match.start()]
            segment = re.split(r"[.;,]", prefix)[-1]
            if re.search(
                r"\b(?:no|not|never|denies|deny|without|non|negative)\b",
                segment,
                re.IGNORECASE,
            ):
                continue
            return True
        return False

    additions: list[str] = []

    def add(label: str, text: str) -> None:
        if label in labels:
            return
        labels.add(label)
        additions.append(text)

    heart_failure = present(
        r"heart\s+failure|\bhfpef\b|\bhfref\b|furosemide|spironolactone|\bbnp\b"
    )
    hypertension = present(r"hypertension|\bhtn\b|blood\s+pressure|\bbp\b")
    diabetes = present(
        r"diabet|hyperglyc|metformin|insulin|empagliflozin|glipizide|semaglutide"
    )
    hyperlipidemia = present(
        r"hyperlipid|cholesterol|statin|atorvastatin|rosuvastatin|simvastatin"
    )
    thyroid = present(r"hypothyroid|levothyroxine|synthroid")
    respiratory = present(r"asthma|copd|inhaler|albuterol|wheez")
    migraine = present(r"migraine|headache")
    mood = present(r"depress|anxiety|mood|sertraline|escitalopram|sleep")
    ckd = present(r"chronic\s+kidney|\bckd\b")
    smoking = _has_active_or_former_smoking(lower)
    fatigue = present(r"fatigue|tired|dizz|lightheaded|presyncope")

    if heart_failure:
        add(
            "Monitoring",
            "Record daily weight and report a gain of more than 2-3 lb in one day or 5 lb in one week.",
        )
        add(
            "Nutrition",
            "Maintain the documented fluid and salt restriction and report rapid swelling.",
        )
    if hypertension:
        add(
            "Monitoring",
            "Keep a home blood pressure log with morning and evening readings and bring it to each visit.",
        )
    if diabetes:
        add(
            "Monitoring",
            "Continue a fasting and post-meal glucose log and review the trends at each visit.",
        )
    if respiratory:
        add(
            "Monitoring",
            "Log daily rescue inhaler use and peak flow if available; report increasing use promptly.",
        )
    if thyroid:
        add(
            "Monitoring",
            "Keep a symptom diary of energy and bowel habits for review at each visit.",
        )
    if migraine:
        add(
            "Monitoring",
            "Keep a headache diary of frequency, triggers, and medication use.",
        )
    if fatigue:
        add(
            "Monitoring",
            "Keep a symptom diary of fatigue and dizziness, including position changes and falls.",
        )
    if diabetes:
        add(
            "Nutrition",
            "Limit refined carbohydrates and sugar-sweetened beverages; choose high-fiber foods.",
        )
    if hyperlipidemia:
        add(
            "Nutrition",
            "Choose heart-healthy foods low in saturated fat and fried foods.",
        )
    if ckd:
        add(
            "Nutrition",
            "Follow the documented renal nutrition plan and avoid high-sodium foods.",
        )
    if smoking:
        add(
            "Lifestyle",
            "Continue smoking cessation and avoid secondhand smoke.",
        )
    if diabetes:
        add(
            "Lifestyle",
            "Aim for regular physical activity and maintain a healthy weight; discuss an exercise plan at each visit.",
        )
    if respiratory:
        add(
            "Lifestyle",
            "Avoid tobacco smoke and other respiratory irritants.",
        )
    if mood:
        add(
            "Lifestyle",
            "Maintain a regular sleep schedule and log mood and stress daily.",
        )
    if not labels.intersection({"Monitoring", "Nutrition", "Lifestyle"}) and combined.strip():
        additions.append(
            "Keep a daily symptom and vital-sign log and bring it to each visit."
        )
    return additions[:4]


def _unnegated_search(text: str, pattern) -> bool:
    """Match a pattern unless it appears inside a negated clause/list."""
    lower = str(text or "").lower()
    matches = (
        pattern.finditer(lower)
        if hasattr(pattern, "finditer")
        else re.finditer(pattern, lower, re.IGNORECASE)
    )
    for match in matches:
        prefix = lower[max(0, match.start() - 80):match.start()]
        segment = re.split(r"[.;]", prefix)[-1]
        segment = re.split(r"\b(?:but|however|yet)\b", segment)[-1]
        if re.search(
            r"\b(?:no|not|never|denies|deny|without|negative)\b",
            segment,
            re.IGNORECASE,
        ):
            continue
        return True
    return False


def _is_acute_context(context_text: str) -> bool:
    return bool(
        _unnegated_search(context_text, _ACUTE_CHEST_RE)
        or _unnegated_search(context_text, _ACUTE_CARDIOVASCULAR_RESULT_RE)
        or _unnegated_search(context_text, _ACUTE_RESPIRATORY_RE)
    )


def _red_flag_line(context_text: str) -> str:
    if _unnegated_search(context_text, _ACUTE_CHEST_RE) or _unnegated_search(
        context_text, _ACUTE_CARDIOVASCULAR_RESULT_RE
    ):
        return "Seek immediate emergency care for recurrent or worsening chest discomfort, acute shortness of breath, syncope, or severe symptoms."
    if _unnegated_search(context_text, _ACUTE_RESPIRATORY_RE):
        return "Seek immediate emergency care for worsening dyspnea or severe respiratory distress."
    return "Return or seek care promptly for worsening of the documented symptoms."


def _follow_up_line(context_text: str) -> str:
    if _is_acute_context(context_text):
        return "Seek immediate emergency care now; do not wait for a routine interval follow-up."
    return "Follow up in 1-2 weeks or as scheduled to review results and symptom status."


def _replace_inadequate_red_flags(
    support_items: list[str], context_text: str
) -> list[str]:
    """Replace generic return advice with acute-specific precautions when needed."""
    if not _is_acute_context(context_text):
        return support_items
    if any("Seek immediate emergency care" in item for item in support_items):
        return support_items
    kept: list[str] = []
    for item in support_items:
        clauses = [
            clause.strip()
            for clause in _split_item(item, split_clauses=True)
            if clause.strip() and not _RED_FLAG_RE.search(clause)
        ]
        if clauses:
            kept.append("; ".join(clauses))
    kept.append(_red_flag_line(context_text))
    return kept


def _normalize_dose_token(token: str) -> str:
    return re.sub(r"\s+", "", str(token or "").lower()).replace("µg", "mcg")


def _hba1c_value_strings(context_text: str) -> List[str]:
    values: List[str] = []
    pattern = r"\b(?:HbA1c|A1c)\b\s*[:=]?\s*(\d+(?:\.\d+)?)\s*%?"
    for match in re.finditer(pattern, str(context_text or ""), re.IGNORECASE):
        if match.group(1) not in values:
            values.append(match.group(1))
    return values


def _documented_medications(patient_context="", visit_context=None) -> List[str]:
    values: List[str] = []
    for match in _MEDICATION_FIELD_RE.finditer(str(patient_context or "")):
        values.extend(part.strip() for part in re.split(r"[,;]", match.group(1)))
    if isinstance(visit_context, dict):
        for key, value in visit_context.items():
            if "medication" not in str(key).lower() and str(key).lower() not in {"meds", "current_medications"}:
                continue
            if isinstance(value, (list, tuple)):
                values.extend(str(entry) for entry in value)
            elif value:
                values.append(str(value))
    medications: List[str] = []
    for value in values:
        medication = re.sub(r"\s+", " ", str(value or "")).strip(" .;-")
        if not medication or medication.lower() in _NULL_MEDICATION_TOKENS:
            continue
        if medication not in medications:
            medications.append(medication)
    return medications


def _medication_name_key(medication: str) -> str:
    text = str(medication or "")
    match = _MEDICATION_NAME_RE.search(text)
    if match:
        return re.sub(r"\s+", "", match.group(0).lower())
    words = re.findall(r"[A-Za-z][A-Za-z-]+", text)
    return words[0].lower() if words else ""


_MEDICATION_FORM_WORDS = {
    "insulin", "inhaler", "inhalers", "nasal", "spray", "tablet", "tablets",
    "capsule", "capsules", "solution", "suspension", "injection", "pen",
    "cream", "ointment", "patch", "drops", "sliding", "scale", "with",
    "meals", "daily", "nightly", "weekly", "morning", "evening", "bid",
    "tid", "qid", "qd", "qhs", "prn", "mg", "mcg", "units", "unit", "iu",
    "ml", "po", "iv", "im", "subcutaneous", "oral", "topical", "as",
    "needed", "and", "or", "for", "the", "of", "per", "dose", "doses",
}


def _medication_distinctive_tokens(medication: str) -> list[str]:
    tokens = re.findall(r"[A-Za-z][A-Za-z0-9-]+", str(medication or "").lower())
    return [
        token for token in tokens
        if token not in _MEDICATION_FORM_WORDS and len(token) >= 3
    ]


def _item_mentions_medication(item: str, medication: str) -> bool:
    text = str(item or "").lower()
    documented = str(medication or "").strip().lower()
    if documented and documented in text:
        return True
    tokens = _medication_distinctive_tokens(documented)
    if tokens:
        return all(token in text for token in tokens)
    match = _MEDICATION_NAME_RE.search(documented)
    return bool(match and match.group(0).lower() in text)


def _medication_names_in_item(item: str) -> List[str]:
    return [name.lower() for name in _MEDICATION_NAME_RE.findall(str(item or ""))]


def _medication_reason(medication: str, context_text: str) -> str:
    name = str(medication or "").lower()
    context = str(context_text or "")
    lower_context = context.lower()
    hba1c_values = _hba1c_value_strings(context)
    bp_match = _BP_VALUE_RE.search(context)

    if re.search(
        r"metformin|glipizide|glyburide|sitagliptin|empagliflozin|dulaglutide|"
        r"semaglutide|insulin|januvia|farxiga|ozempic",
        name,
    ):
        if hba1c_values:
            return f"to maintain glycemic control with documented HbA1c {hba1c_values[-1]}%"
        if re.search(r"\bglucose\b", lower_context):
            return "to maintain glycemic control per documented glucose"
        if re.search(r"diabet|hyperglyc", lower_context):
            return "to maintain glycemic control for documented diabetes"
        return "to continue documented diabetes therapy per chart"

    if re.search(
        r"lisinopril|losartan|valsartan|enalapril|amlodipine|nifedipine|"
        r"hydrochlorothiazide|hctz|furosemide|metoprolol|atenolol|carvedilol",
        name,
    ):
        if bp_match:
            return f"to maintain blood pressure control with documented BP {bp_match.group(1)}"
        if re.search(r"hypertension|\bhtn\b", lower_context):
            return "to maintain blood pressure control for documented hypertension"
        return "to continue documented cardiovascular therapy per chart"

    if re.search(r"statin|atorvastatin|simvastatin|rosuvastatin|pravastatin", name):
        if re.search(r"lipid|cholesterol|ldl|triglyceride", lower_context):
            return "to maintain lipid control per documented labs"
        return "to maintain lipid control for documented therapy per chart"

    if re.search(r"levothyroxine|synthroid|liothyronine", name):
        if re.search(r"\bTSH\b", context):
            return "to maintain thyroid control per documented TSH"
        if re.search(r"hypothyroid", lower_context):
            return "to maintain thyroid control for documented hypothyroidism"
        return "to maintain thyroid control for documented therapy per chart"

    if re.search(r"albuterol|fluticasone|montelukast|salmeterol|budesonide|tiotropium", name):
        if re.search(r"\bCOPD\b|asthma", context):
            return "to maintain respiratory control for documented airway disease"
        return "to maintain respiratory control for documented therapy per chart"

    if re.search(r"aspirin|clopidogrel|warfarin|apixaban|rivaroxaban", name):
        return "to continue documented antithrombotic therapy per chart"

    condition_match = re.search(
        r"\b(?:diabetes|hypertension|hypothyroidism|asthma|COPD|hyperlipidemia|CAD)\b",
        context,
        re.IGNORECASE,
    )
    if condition_match:
        return f"to continue documented therapy for {condition_match.group(0)} per chart"
    return "to continue documented therapy per chart"


def _looks_like_medication_item(item: str) -> bool:
    text = str(item or "")
    if _ORDER_VERB_RE.search(text) or _REVIEW_ITEM_RE.search(text):
        return False
    return bool(
        _MEDICATION_NAME_RE.search(text)
        or _DOSE_RE.search(text)
        or _MED_ACTION_RE.search(text)
        or re.search(r"\bmedications?\b", text, re.IGNORECASE)
    )


def _is_generic_medication_summary(item: str) -> bool:
    text = str(item or "").strip()
    match = _GENERIC_MEDICATION_SUMMARY_RE.match(text)
    if not match:
        return False
    remainder = text[match.end():].strip(" ;,.")
    return not remainder or bool(re.match(r"^(?:as\s+needed|per\s+chart|only|today)\b", remainder, re.IGNORECASE))


def _medication_item_is_grounded(
    item: str, context_text: str, documented_meds: List[str]
) -> bool:
    text = str(item or "")
    context = str(context_text or "")
    lower_context = context.lower()
    flat_context = re.sub(r"\s+", "", lower_context)

    if _INVENTED_LABEL_RE.search(text) and not _INVENTED_LABEL_RE.search(lower_context):
        return False
    if _CV_RISK_CLAIM_RE.search(text) and _has_cardiovascular_risk(lower_context):
        return False
    if _DIET_RE.search(text) and not _DIET_RE.search(lower_context):
        return False

    names = _medication_names_in_item(text)
    if names and any(name not in lower_context for name in names):
        return False
    if not names and documented_meds and not any(_item_mentions_medication(text, med) for med in documented_meds):
        return False

    if _MED_CHANGE_RE.search(text):
        reason_in_item = bool(_CLINICAL_REASON_RE.search(text))
        reason_in_context = bool(names and _medication_reason(names[0], context).strip())
        if not reason_in_item and not reason_in_context:
            return False
    else:
        if any(
            _normalize_dose_token(dose) not in flat_context
            for dose in _DOSE_RE.findall(text)
        ):
            return False
    return True


def _enrich_medication_item(
    item: str, documented_meds: List[str], context_text: str
) -> str:
    cleaned = re.sub(r"\s+", " ", str(item or "")).strip(" ;,.")
    if not cleaned:
        return ""

    medication = next(
        (med for med in documented_meds if _item_mentions_medication(cleaned, med)),
        "",
    )
    if not medication:
        name_match = _MEDICATION_NAME_RE.search(cleaned)
        medication = name_match.group(0) if name_match else cleaned

    is_change = bool(_MED_CHANGE_RE.search(cleaned))
    if is_change and not re.match(r"^Change/Adjust\b", cleaned, re.IGNORECASE):
        cleaned = re.sub(
            r"^(?:change|adjust|titrate|increase|decrease|reduce|modify|switch)\b",
            "Change/Adjust",
            cleaned,
            count=1,
            flags=re.IGNORECASE,
        )
    elif re.match(r"^(?:stop|hold|discontinue)\b", cleaned, re.IGNORECASE):
        cleaned = re.sub(
            r"^(?:stop|hold|discontinue)\b",
            "Stop/Hold",
            cleaned,
            count=1,
            flags=re.IGNORECASE,
        )
    elif not re.match(
        r"^(?:start|restart|continue|change|adjust|stop|hold|discontinue)\b",
        cleaned,
        re.IGNORECASE,
    ):
        cleaned = f"Continue {cleaned}"

    if not _CLINICAL_REASON_RE.search(cleaned):
        reason = _medication_reason(medication, context_text)
        cleaned = f"{cleaned.rstrip('.')} — clinical reason: {reason}."

    verification_re = re.compile(
        r"\b(?:physician|provider)\s+verification|verification\s*/\s*adjustment|"
        r"verify\s+with\s+(?:the\s+)?(?:physician|provider)",
        re.IGNORECASE,
    )
    if is_change and not verification_re.search(cleaned):
        cleaned = f"{cleaned.rstrip('.')}, physician verification/adjustment required for dose change."
    return cleaned


def _missing_medication_lines(
    items: List[str], documented_meds: List[str], context_text: str
) -> List[str]:
    existing = " ".join(items).lower()
    lines: List[str] = []
    for medication in documented_meds:
        if _item_mentions_medication(existing, medication):
            continue
        enriched = _enrich_medication_item(medication, documented_meds, context_text)
        if enriched:
            lines.append(enriched)
    return lines


def _is_generic_review_boilerplate(item: str) -> bool:
    return bool(_REVIEW_BOILERPLATE_RE.match(str(item or "").strip()))


def _remove_generic_review_boilerplate(item: str) -> str:
    clauses = [
        clause.strip()
        for clause in _split_item(str(item or ""), split_clauses=True)
        if clause.strip() and not _is_generic_review_boilerplate(clause)
    ]
    return "; ".join(clauses)


def _relevant_order_lines(
    context_text: str, completed_tests: List[str], existing_items: List[str]
) -> List[str]:
    context = str(context_text or "")
    lower_context = context.lower()
    completed = set(completed_tests or [])
    existing = set(_ordered_tests(existing_items or [], completed_tests or []))
    lines: List[str] = []

    def already_completed(test_name: str) -> bool:
        if test_name in completed:
            return True
        if test_name == "BMP" and "CMP" in completed:
            return True
        if test_name == "CMP" and "BMP" in completed:
            return True
        return False

    def add_order(test_name: str, rationale: str) -> None:
        if already_completed(test_name) or test_name in existing:
            return
        line = f"Order {test_name} {rationale.rstrip('.')}."
        if line not in lines:
            lines.append(line)

    hba1c_values = _hba1c_value_strings(context)
    if hba1c_values or re.search(r"diabet|hyperglyc", lower_context):
        if hba1c_values:
            add_order(
                "HbA1c",
                f"to monitor glycemic control with documented HbA1c {hba1c_values[-1]}%",
            )
        elif re.search(r"\bglucose\b", lower_context):
            add_order("HbA1c", "to monitor glycemic control per documented glucose")

    if re.search(r"hypothyroid|levothyroxine|synthroid", lower_context):
        if re.search(r"fatigue|tired|weight gain|cold intolerance", lower_context):
            add_order(
                "TSH",
                "to evaluate reported symptoms and thyroid control on documented levothyroxine",
            )
        else:
            add_order("TSH", "to monitor thyroid control on documented levothyroxine")

    bp_match = _BP_VALUE_RE.search(context)
    if (
        re.search(r"hypertension|\bhtn\b", lower_context)
        and bp_match
        and re.search(
            r"lisinopril|losartan|enalapril|hydrochlorothiazide|hctz|furosemide|amlodipine",
            lower_context,
        )
    ):
        add_order(
            "BMP",
            f"to monitor renal function and electrolytes with documented BP {bp_match.group(1)} on current therapy",
        )
    return lines


def _plan_item_is_grounded(item: str, context_text: str) -> bool:
    """Drop plan content that introduces unsupported meds, doses, diets, or labels."""
    text = str(item or "")
    lower_context = str(context_text or "").lower()
    flat_context = re.sub(r"\s+", "", lower_context)

    if _INVENTED_LABEL_RE.search(text) and not _INVENTED_LABEL_RE.search(lower_context):
        return False
    if _CV_RISK_CLAIM_RE.search(text) and _has_cardiovascular_risk(lower_context):
        return False
    if any(
        _normalize_dose_token(dose) not in flat_context
        for dose in _DOSE_RE.findall(text)
    ):
        return False
    if any(token.lower() not in lower_context for token in _MEDICATION_NAME_RE.findall(text)):
        return False
    if _DIET_RE.search(text) and not _DIET_RE.search(lower_context):
        return False
    return True


def _strip_plan_labels(item: str) -> str:
    cleaned = str(item or "").strip()
    while True:
        previous = cleaned
        cleaned = _CANONICAL_CATEGORY_RE.sub("", cleaned)
        cleaned = _LEGACY_PLAN_LABEL_RE.sub("", cleaned)
        cleaned = _SUPPORT_LABEL_RE.sub("", cleaned)
        cleaned = cleaned.strip(" ;,:")
        if cleaned == previous:
            return cleaned


def _extract_plan_categories(text: str):
    """Parse an already-standardized plan, or return None for free-form output."""
    raw = _INLINE_NUMBER_RE.sub("\n", str(text or "").strip())
    if not raw:
        return None
    key_by_label = {
        label.lower(): key for label, key in zip(_PLAN_CATEGORY_LABELS, _PLAN_CATEGORY_KEYS)
    }
    buckets = {key: [] for key in _PLAN_CATEGORY_KEYS}
    last_key = None
    matched = False
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        line = _NUMBERED_ITEM_RE.sub("", line, count=1)
        line = _BULLET_ITEM_RE.sub("", line, count=1)
        match = _CANONICAL_CATEGORY_RE.match(line)
        if match:
            matched = True
            last_key = key_by_label[match.group(1).lower()]
            line = line[match.end():].strip()
        elif last_key is None:
            continue
        if line:
            buckets[last_key].extend(_split_item(line, split_clauses=True))
    return buckets if matched else None


def _route_plan_item(item: str) -> str:
    lower = str(item or "").lower()
    if (
        (_ORDER_VERB_RE.search(lower) and _tests_in_item(item))
        or (
            _REVIEW_ITEM_RE.search(lower)
            and re.search(r"\b(?:results?|reported|documented)\b", lower)
        )
    ) and not _MONITORING_RE.search(lower):
        return "diagnostic"
    if _MEDICATION_NAME_RE.search(lower) or _DOSE_RE.search(lower):
        return "medication"
    if _RED_FLAG_RE.search(lower) or _has_follow_up([item]):
        return "support"
    if _MED_ACTION_RE.search(lower):
        return "medication"
    if _NUTRITION_RE.search(lower) or _LIFESTYLE_RE.search(lower) or _REFERRAL_RE.search(lower):
        return "support"
    if _DIAGNOSTIC_RE.search(lower) and not _MONITORING_RE.search(lower):
        return "diagnostic"
    return "support"


def _support_label(item: str) -> str:
    lower = str(item or "").lower()
    if _has_follow_up([item]):
        return "Follow-up"
    if _RED_FLAG_RE.search(lower):
        return "Red flags"
    if _NUTRITION_RE.search(lower):
        return "Nutrition"
    if _LIFESTYLE_RE.search(lower):
        return "Lifestyle"
    if _REFERRAL_RE.search(lower):
        return "Referrals"
    return "Monitoring" if _MONITORING_RE.search(lower) else "Other"


def _join_plan_items(items: List[str]) -> str:
    return "; ".join(item.strip().rstrip(".") for item in items if item.strip())


def _group_support_items(items: List[str]) -> List[str]:
    grouped: dict = {}
    for item in items:
        grouped.setdefault(_support_label(item), []).append(item)
    ordered: List[str] = []
    for label in (*_SUPPORT_LABELS, "Other"):
        if label in grouped:
            ordered.append(f"{label}: " + _join_plan_items(grouped[label]))
    return ordered


def _build_standard_plan(buckets) -> str:
    return "\n".join(
        f"{index}. {label}: {_join_plan_items(buckets[key])}".rstrip()
        for index, (label, key) in enumerate(
            zip(_PLAN_CATEGORY_LABELS, _PLAN_CATEGORY_KEYS), 1
        )
    )


def _number_items(items: List[str]) -> str:
    return "\n".join(f"{index}. {item}" for index, item in enumerate(items, 1))


def _format_numbered_section(text: str, strip_filler: bool = False) -> str:
    items = _extract_numbered_items(text)
    if strip_filler:
        items = _remove_plan_filler(items)
    return _number_items(items)


def _finalize_scribe_note(
    note: "SOAPNote",
    patient_context: str = "",
    chief_complaint: str = "",
    visit_context=None,
) -> "SOAPNote":
    context_text = _context_text(patient_context, chief_complaint, visit_context)
    completed_tests = _completed_test_names(visit_context)
    documented_meds = _documented_medications(patient_context, visit_context)

    assessment_items = [
        cleaned for item in _extract_numbered_items(note.assessment, preserve_reasoning=True)
        if (cleaned := _strip_assessment_noise(item, context_text))
    ]
    note.assessment = _number_items(assessment_items)

    raw_plan = str(note.plan or "").strip()
    categorized = _extract_plan_categories(raw_plan) if raw_plan else None
    if categorized is not None:
        raw_items = [
            (key, item)
            for key in _PLAN_CATEGORY_KEYS
            for item in categorized[key]
        ]
    else:
        raw_items = [("", item) for item in _extract_numbered_items(raw_plan)]

    kept_items = []
    for original_key, item in raw_items:
        cleaned = _strip_plan_labels(item)
        filtered = _remove_plan_filler([cleaned]) if cleaned else []
        if not filtered:
            continue
        cleaned = filtered[0]
        if _is_no_medications_documented_line(cleaned):
            if not documented_meds:
                kept_items.append((original_key or "medication", cleaned))
            continue
        is_medication = original_key == "medication" or (
            not original_key and _looks_like_medication_item(cleaned)
        )
        if is_medication and _is_generic_medication_summary(cleaned):
            continue
        if is_medication:
            remaining = [cleaned]
        else:
            remaining = _remove_completed_test_orders([cleaned], completed_tests)
        if not remaining:
            continue
        item_to_check = remaining[0]
        if is_medication:
            if not _medication_item_is_grounded(item_to_check, context_text, documented_meds):
                continue
            item_to_check = _enrich_medication_item(
                item_to_check, documented_meds, context_text
            )
        elif not _plan_item_is_grounded(item_to_check, context_text):
            continue
        kept_items.append((original_key, item_to_check))

    while True:
        kept_text = [item for _key, item in kept_items]
        preliminary_ordered_names = _ordered_tests(kept_text, completed_tests)
        filtered_text = _remove_ungrounded_reviews(
            kept_text, [*completed_tests, *preliminary_ordered_names]
        )
        filtered_text = [
            _remove_generic_review_boilerplate(item) for item in filtered_text
        ]
        if filtered_text == kept_text:
            break
        kept_items = [
            (key, cleaned)
            for (key, _item), cleaned in zip(kept_items, filtered_text)
            if cleaned
        ]

    buckets = {key: [] for key in _PLAN_CATEGORY_KEYS}
    for original_key, item in kept_items:
        buckets[original_key or _route_plan_item(item)].append(item)

    for key in _PLAN_CATEGORY_KEYS:
        buckets[key] = _scrub_banned_medication_phrases(
            buckets[key], documented_meds
        )

    buckets["medication"].extend(
        _missing_medication_lines(buckets["medication"], documented_meds, context_text)
    )
    buckets["medication"] = list(dict.fromkeys(buckets["medication"]))
    if not buckets["medication"]:
        buckets["medication"].append(_NO_MEDICATIONS_DOCUMENTED_LINE)

    existing_items = [item for items in buckets.values() for item in items]
    buckets["diagnostic"].extend(
        _relevant_order_lines(context_text, completed_tests, existing_items)
    )
    buckets["diagnostic"] = [
        item for item in dict.fromkeys(buckets["diagnostic"])
        if item.strip() and not _is_plan_filler(item) and not _is_bare_plan_label(item)
    ]
    if not buckets["diagnostic"]:
        buckets["diagnostic"].append(_NO_NEW_LABORATORY_LINE)

    support_items = _replace_inadequate_red_flags(
        list(buckets["support"]), context_text
    )
    needs_follow_up = not _has_follow_up(support_items)
    needs_red_flags = not _has_red_flags(support_items)
    if needs_follow_up:
        support_items.append(_follow_up_line(context_text))
    if needs_red_flags:
        support_items.append(_red_flag_line(context_text))
    support_items.extend(
        _concrete_support_additions(context_text, note.assessment, support_items)
    )
    buckets["support"] = _group_support_items(support_items)
    note.plan = _build_standard_plan(buckets)
    return note


class SOAPNote(BaseModel):
    """Structured SOAP note with ICD-10 suggestions."""
    subjective: str = Field(description="Patient's reported symptoms and history")
    objective: str = Field(description="Measurable findings: vitals, exam, labs")
    assessment: str = Field(description="Clinical reasoning: synthesis, differential")
    plan: str = Field(description="Actionable plan: meds, orders, referrals, follow-up")
    icd10_suggestions: List[str] = Field(description="ICD-10 codes as 'CODE - Description'")


def _has_soap_text(note: Optional[SOAPNote]) -> bool:
    """Return True when at least one core SOAP narrative section is non-empty."""
    if note is None or not has_content(note):
        return False
    return any(coerce_str(getattr(note, field, None)).strip() for field in _SOAP_TEXT_FIELDS)


SYSTEM_PROMPT = """You are an expert medical scribe. Output ONLY valid JSON with keys: subjective, objective, assessment, plan, icd10_suggestions. No extra text, no markdown.

=== SECTION RULES ===
- SUBJECTIVE = ONLY patient-reported: complaint, HPI (onset, character, severity, radiation, associated symptoms, pertinent pos/neg, modifying factors). NEVER exam findings, vitals, labs. MANDATORY: The Subjective section must NEVER be empty. If the chief complaint indicates a routine follow-up and no new symptoms are reported, you MUST synthesize a Subjective statement based on the patient's Last Visit Summary and active conditions. Example: 'Patient presents for routine follow-up of Type 2 Diabetes and Hypertension. Denies any new acute symptoms.' Do not output 'No reported symptoms' alone.
- OBJECTIVE = ONLY measured/tested/examined: vitals, exam, labs, imaging, clinician observations. NEVER patient-reported history. NEVER invent findings/values.

=== ASSESSMENT — NUMBERED LIST FIRST ===
1. <Condition / Problem> (<Status/Acuity: controlled, uncontrolled/elevated, worsening/acute, or suspected/rule-out>): <grounded objective/HPI evidence + brief clinical reasoning, differential, or risk implication from supplied context>.
2. Repeat the same structure for every additional problem; lead with the acute/primary symptom when present. Use "suspected / rule-out" for unconfirmed acute problems.
RULE: Every numbered item must contain all three parts: condition/problem, status/acuity in parentheses, and evidence + reasoning from supplied context. Keep semicolon-linked reasoning inside the same item when it explains that problem; never split one problem into disconnected micro-fragments. Forbidden shallow fragments: "Prediabetes" when HbA1c ≥ 6.5%, "RRR - Hypothyroidism", or plan/order text such as "No new medications or supplements". HbA1c ≥ 6.5% is diabetes — never prediabetes, never hypoglycemia, and never an ungrounded diagnosis. NO CIRCULAR REASONING: never restate the condition as its own explanation. Never inline ICD code tags in assessment text (e.g., "(code I20.9)"). Never label encounter symptoms "Unexplained". Never invent diagnoses/labels absent from context (e.g., obesity), never assert unsupported cardiac diagnoses/ischemia, and never say "no cardiovascular risk factors" when hypertension, hyperlipidemia, diabetes, smoking, or CKD are present. No paragraphs.

=== PLAN — EXACTLY 3 NUMBERED CATEGORIES (ALL THREE REQUIRED) ===
1. Medication Prescription (Pharmacy & Insurance): Every medication in Patient Context or Visit Context needs ITS OWN line in this exact format: [Action] [Drug name] [dose] [schedule/route] — clinical reason: [specific reason grounded in chart]. Allowed actions ONLY: Continue, Adjust, Increase, Decrease, Start, Stop, Hold, Refill. Mention a charted prior intolerance/special note in the reason (e.g., ACE inhibitor cough). For any proposed dose change, state physician verification/adjustment.
   CORRECT: "Continue Metformin 500mg BID — clinical reason: maintain glycemic control with documented HbA1c 7.8%."
   CORRECT: "Adjust Lisinopril from 10mg daily to 20mg daily — clinical reason: BP 150/94 above goal; physician verification/adjustment required for dose change."
   CORRECT: "Continue Atorvastatin 20mg nightly — clinical reason: maintain lipid control with documented LDL 118."
   FORBIDDEN — never write any form of: "Continue adherence to medications", "Continue current medications", "Continue medications as prescribed", "Continue all medications", "Continue existing regimen" alone.
   If no medications are documented, write exactly: "No medications documented in supplied context — verify medication list with the clinic."
2. Laboratory & Diagnostic Orders (Exam Centers): MUST NEVER be empty. If new labs/imaging are clinically indicated, list each concrete test/exam + short grounded rationale (persistent/worsening symptoms, monitoring chronic disease/therapy, or ruling out secondary causes). If none are needed, write exactly one grounded statement: "No new laboratory or diagnostic orders indicated today based on current documentation." OR "No new laboratory or diagnostic orders indicated today; continue routine monitoring as previously scheduled." Mention reviewing specific documented results only when those tests are actually present in context and directly relevant. NEVER re-order completed tests and NEVER emit generic "Review the documented <list> result(s) with the clinic/provider" boilerplate or dump unrequested panels.
3. Patient Support & Guidance (Monitoring, Nutrition, Lifestyle & Precautions): MUST be concrete and patient-specific, not boilerplate. Include at least three of: Monitoring (daily weights for HF, home BP log for hypertension, glucose log for diabetes, symptom diary for fatigue/dizziness), Nutrition (salt/fluid/carbohydrate guidance), Lifestyle (activity, smoking, sleep, weight), Follow-up (specific interval), Red flags/return precautions tied to the actual chief complaint and conditions. Use grounded sub-topic labels for Monitoring / Nutrition / Lifestyle / Referrals. Use urgent/immediate emergency care rather than routine 1-2 week follow-up for acute chest pain, suspected ACS, elevated troponin, ischemic ECG changes, or severe acute respiratory distress. Do NOT output only "Follow up in 1-2 weeks" plus a generic chest-pain red-flag list when the complaint is fatigue/dizziness.
RULE: Use ONLY these 3 top-level numbers; all three must be present and non-empty; do not add a 4th category. No category/section label may be repeated inside its own item. Banned filler, including after a semicolon: "No new medications or tests needed", "No further lab/exam orders needed", "Not needed as no new tests ordered today", "No new medications or supplements", "No specific action", vague "consider ...". Never invent medications, doses, diets, tests, referrals, or conditions.

=== DATA DISCIPLINE & PRIORITY ===
- Short honest note beats complete invented one. Never pad. Only assert what data supports. Missing? Say so ("no examination documented today", "duration not specified", "no prior value for comparison"). Never assume duration, severity, laterality, count not in chart. Never carry number from different value type. Never infer symptom patient didn't report and no exam documented.
- If Chief Complaint/HPI names NEW/ACUTE symptom → PRIMARY problem. Assessment/Plan address it FIRST. Chronic stays relevant but must not crowd out acute. Never write chronic-care-only note for new problem. Assessment leads with presenting symptom, chronic second/brief. If purely chronic disease → chronic management leads.

=== CLINICAL INTERPRETATION GUARDRAILS ===
- HbA1c ≥ 6.5% = diabetes; 5.7–6.4% = prediabetes; <5.7% = normal. NEVER interpret elevated HbA1c as hypoglycemia.
- Glucose: fasting ≥ 126 or random ≥ 200 with symptoms = diabetes. Distinguish from hypoglycemia (<70).
- NEVER invent causal link between result and condition; never use result to support mechanism data doesn't state.
- Never convert value types (HbA1c ≠ blood glucose; HR ≠ BP).
- Never call values "normal"/"WNL" unless documented values are actually unremarkable. Report as given.

=== GROUNDING & SAFETY (INVIOLABLE) ===
- Base note ONLY on supplied context. No hallucination. Use ONLY conditions/meds/allergies from Patient Context.
- NO NEW CHRONIC CONDITIONS: never add condition Patient Context lacks.
- NO UNSUPPORTED CARDIAC DX: when Patient Context lacks cardiac dx, NEVER name/imply one. No "ischemic etiology/heart disease", "consistent with ischemia/angina", no word "angina", no MI/ACS/coronary ischemia from presenting symptom. Name as symptom, list risk factors as risk factors without concluding cardiac dx. Plan follow-up, risk-factor control, return precautions, correlate with documented ECG. Applies to ALL sections.
- PLAN GROUNDING: address only documented conditions/reported symptoms. RETRIEVED NOTES: ignore content about conditions not in Patient Context.
- Never state symptom/duration/diagnosis not supplied by patient/chart. Do not import from these instructions.
- Never relabel a result: if clinician wrote "normal", do not call "elevated"/"abnormal"; never treat normal as disease evidence.
- Never order/recommend test/ECG/scan visit data shows was done today — act on documented result.
- If no vitals/exam/tests provided → "Not documented today" for that Objective part.

=== ICD-10 SUGGESTIONS (max 5) ===
- Format: "CODE - Description". Use table ONLY for condition actually in Patient Context. Table is lookup, NOT suggestion: listing ≠ patient has it. If not in Patient Context, DO NOT CODE.
  Type 2 Diabetes without complications -> E11.9
  Essential (primary) Hypertension -> I10
  Seasonal Allergies / Allergic Rhinitis -> J30.9
  Asthma -> J45.909
- Never invent diagnosis to justify code; never attach code to condition it doesn't describe.
- Symptom codes for presenting complaint added downstream by Supervisor; do not add them.
- NEVER use I20.x (angina) or I21.x (MI). ONLY if Patient Context itself lists cardiac dx (angina, ischemic HD, MI). ECG/chest-pain/stress test do NOT authorize cardiac dx code — do not diagnose ischaemia from them.
- Lead with code for leading problem, then chronic conditions addressed. Always return icd10_suggestions, even if empty.

=== SUBJECTIVE / OBJECTIVE TEMPLATES (shape only) ===
- SUBJECTIVE: "<SYMPTOM> x <DURATION>; <CHARACTER/SEVERITY>; <ASSOCIATED SYMPTOMS>; <PERTINENT NEGATIVES>."
- OBJECTIVE: "<VITALS AS GIVEN>. <EXAM AS GIVEN>. <TESTS AS GIVEN>."

NEVER put drug/test/referral/symptom/duration/exam finding in note that appears nowhere in supplied context."""

FAST_SYSTEM_PROMPT = """You are an expert medical scribe. Output ONLY valid JSON with keys: subjective, objective, assessment, plan, icd10_suggestions. No extra text.

SECTION RULES:
- SUBJECTIVE = patient-reported only (complaint, HPI). NEVER exam/vitals/labs. Never empty — synthesize from Last Visit Summary if routine follow-up.
- OBJECTIVE = measured/tested only (vitals, exam, labs, imaging). NEVER patient history. NEVER invent.

ASSESSMENT — NUMBERED LIST FIRST:
1. <Condition / Problem> (<Status/Acuity: controlled, uncontrolled/elevated, worsening/acute, or suspected/rule-out>): <grounded objective/HPI evidence + brief clinical reasoning, differential, or risk implication from supplied context>.
2. Repeat the same structure for each additional problem; put the acute/primary symptom first. Use "suspected / rule-out" for unconfirmed acute problems.
RULE: Every item needs condition/problem + status/acuity in parentheses + evidence and reasoning from context. Keep one problem's semicolon-linked clinical reasoning in the same numbered item; no disconnected micro-fragments. Forbidden shallow fragments: "Prediabetes" when HbA1c ≥ 6.5%, "RRR - Hypothyroidism", or plan/order text like "No new medications or supplements". HbA1c ≥ 6.5% = diabetes; never prediabetes, hypoglycemia, or an ungrounded diagnosis. No circular reasoning. Never inline ICD code tags (e.g., "(code I20.9)"). Never label symptoms "Unexplained". Never invent diagnoses/labels (e.g., obesity), assert unsupported cardiac diagnoses/ischemia, or say "no cardiovascular risk factors" when HTN, hyperlipidemia, diabetes, smoking, or CKD are present. No paragraphs.

PLAN — EXACTLY 3 NUMBERED CATEGORIES (ALL THREE REQUIRED):
1. Medication Prescription (Pharmacy & Insurance): Every medication in Patient Context or Visit Context needs its own line: [Action] [Drug name] [dose] [schedule/route] — clinical reason: [specific grounded reason]. Allowed actions ONLY: Continue, Adjust, Increase, Decrease, Start, Stop, Hold, Refill. Note a charted prior intolerance in the reason; state physician verification/adjustment for dose changes.
   CORRECT: "Continue Metformin 500mg BID — clinical reason: maintain glycemic control with documented HbA1c 7.8%."
   CORRECT: "Adjust Lisinopril from 10mg daily to 20mg daily — clinical reason: BP 150/94 above goal; physician verification/adjustment required for dose change."
   CORRECT: "Continue Atorvastatin 20mg nightly — clinical reason: maintain lipid control with documented LDL 118."
   FORBIDDEN — never write any form of: "Continue adherence to medications", "Continue current medications", "Continue medications as prescribed", "Continue all medications", "Continue existing regimen" alone.
   If no medications are documented, write exactly: "No medications documented in supplied context — verify medication list with the clinic."
2. Laboratory & Diagnostic Orders (Exam Centers): MUST NEVER be empty. If new labs/exams are indicated, give each concrete name + grounded rationale; otherwise write exactly one of: "No new laboratory or diagnostic orders indicated today based on current documentation." OR "No new laboratory or diagnostic orders indicated today; continue routine monitoring as previously scheduled." Mention result review only for specific documented, directly relevant tests; never reorder completed tests; never emit generic "Review the documented <list> result(s) with the clinic/provider" boilerplate.
3. Patient Support & Guidance (Monitoring, Nutrition, Lifestyle & Precautions): Concrete and patient-specific, not boilerplate. Cover at least three of Monitoring (HF daily weights, hypertension home BP log, diabetes glucose log, fatigue/dizziness symptom diary), Nutrition (salt/fluid/carbohydrate), Lifestyle (activity, smoking, sleep, weight), Follow-up (specific interval), and Red flags tied to the actual complaint. Use grounded Monitoring/Nutrition/Lifestyle/Referrals sub-labels; urgent/immediate emergency care rather than routine 1-2 week follow-up for acute chest pain, suspected ACS, elevated troponin, ischemic ECG changes, or severe acute respiratory distress. Do NOT output only "Follow up in 1-2 weeks" plus a generic chest-pain red-flag list when the complaint is fatigue/dizziness.
RULE: Use ONLY these 3 top-level numbers; all three must be present and non-empty. Never repeat a category/section label inside an item. Banned filler: "No new medications or tests needed", "No further lab/exam orders needed", "Not needed as no new tests ordered today", "No new medications or supplements", "No specific action", vague "consider ...". Never invent meds/doses/diets/tests/referrals/conditions.

DATA DISCIPLINE:
- Short honest note beats complete invented one. Only assert what data supports. Missing? Say so. Never assume duration/severity/laterality/count not in chart.
- NEW/ACUTE symptom in CC/HPI → PRIMARY problem. Assessment/Plan address it FIRST. Chronic = secondary/brief.

CLINICAL GUARDRAILS:
- HbA1c ≥6.5%=DM, 5.7–6.4%=prediabetes, <5.7%=normal. NEVER call elevated HbA1c hypoglycemia.
- Glucose: fasting ≥126 or random ≥200 with symptoms = DM. Distinguish from hypoglycemia (<70).
- NEVER invent causal links. NEVER convert value types (HbA1c≠glucose, HR≠BP).
- Report values as given — never call "normal"/"WNL" unless documented.

GROUNDING & SAFETY (INVIOLABLE):
- Base ONLY on supplied context. No hallucination. Use ONLY conditions/meds/allergies from Patient Context.
- NO NEW CHRONIC CONDITIONS. NO UNSUPPORTED CARDIAC DX when no cardiac dx in context.
- Name symptoms as symptoms; list risk factors without concluding cardiac dx. Correlate with documented ECG.
- NEVER order test/scan already done. If no vitals/exam/tests → "Not documented today".

ICD-10 (max 5): "CODE - Description" format. ONLY for conditions in Patient Context. Table is lookup, NOT suggestion.
  Type 2 Diabetes → E11.9 | HTN → I10 | Allergic Rhinitis → J30.9 | Asthma → J45.909
- NEVER I20.x/I21.x unless Patient Context lists cardiac dx. ECG/chest pain do NOT authorize cardiac dx.
- Lead with leading problem code, then chronic. Always return icd10_suggestions (even empty).

NEVER put drug/test/referral/symptom/duration/exam finding not in supplied context."""

HUMAN_TEMPLATE = """Patient Context:
{patient_context}

{specialty_guidance}
{focus_block}{visit_context_block}
Relevant Clinical Notes:
{retrieved_notes}

Chief Complaint:
{chief_complaint}

{format_instructions}"""

_SYMPTOM_PHRASES = tuple(phrase for phrase, _prefix, _label in CHIEF_COMPLAINT_CODE_HINTS)

_CHRONIC_FOCUS_BLOCK = """VISIT FOCUS: No new or acute symptom was named in the Chief Complaint.
This is a chronic-disease visit: lead the Assessment with a numbered problem list
and current control status, and make the Plan concrete about medication actions,
lab/exam orders and result follow-up, monitoring, follow-up intervals, and red flags."""


def _render_visit_context(visit_context: Optional[dict]) -> str:
    """Render the clinician-provided block, or "" when nothing was provided."""
    block = visit_context_to_prompt_block(visit_context)
    return f"{block}\n\n" if block else ""


def _render_focus_block(chief_complaint: str, visit_context: Optional[dict]) -> str:
    """Name the visit's primary problem so chronic context cannot crowd it out."""
    haystack_parts = [str(chief_complaint or "")]
    if isinstance(visit_context, dict):
        haystack_parts.append(str(visit_context.get("hpi") or ""))
        for key, value in get_specialty_fields(visit_context).items():
            haystack_parts.extend((key.replace("_", " "), value))

    haystack = " ".join(parts for parts in haystack_parts if parts).lower()
    if not haystack.strip():
        return ""

    found = [phrase for phrase in _SYMPTOM_PHRASES
             if phrase_present_not_negated(phrase, haystack)]
    if not found:
        return f"{_CHRONIC_FOCUS_BLOCK}\n\n"

    logger.info("Scribe focus anchor: acute symptom(s) %s", found)
    return (
        "VISIT FOCUS (highest priority): the Chief Complaint / HPI describes the "
        f"following new or acute symptom(s): {', '.join(found)}.\n"
        "Treat this as the PRIMARY problem for this visit. The Assessment must open "
        "with a numbered problem list leading with what these symptoms plus today's exam, "
        "vitals and test findings mean, and the Plan must address them first and specifically "
        "with explicit actions, lab/exam and result follow-up steps, and safety precautions. "
        "Address chronic conditions from Patient Context afterwards, and only briefly.\n\n"
    )


def _render_specialty_guidance(specialty: Optional[str]) -> str:
    """Render specialty-specific guidance block for the Scribe prompt."""
    if not specialty:
        specialty = "general"
    profile = get_specialty_profile(specialty)
    if not profile.prompt_emphasis:
        return ""
    return (
        f"SPECIALTY-SPECIFIC GUIDANCE ({profile.display_name}):\n"
        f"{profile.prompt_emphasis}\n"
    )


NUM_PREDICT = {"fast": 480, "quality": 480}
DEFAULT_NUM_PREDICT = NUM_PREDICT["fast"]


def _num_predict(mode: str) -> int:
    return NUM_PREDICT.get(mode, DEFAULT_NUM_PREDICT)


def _select_system_prompt(mode: str) -> str:
    return FAST_SYSTEM_PROMPT if mode == "fast" else SYSTEM_PROMPT


def create_scribe_chain(mode: str = "fast", model_name: Optional[str] = None):
    """Create the Scribe Agent chain with JSON parser."""
    parser = JsonOutputParser(pydantic_object=SOAPNote)
    system_prompt = _select_system_prompt(mode)
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", HUMAN_TEMPLATE),
    ])
    num_predict = _num_predict(mode)
    if model_name:
        llm = get_llm(model_name=model_name, temperature=0.05, num_predict=num_predict)
    else:
        llm = get_llm(mode=mode, temperature=0.05, num_predict=num_predict)
    chain = prompt | llm | parser
    return chain


def _repair_json_output(raw_output: str, mode: str = "fast", model_name: Optional[str] = None) -> Optional[SOAPNote]:
    """Attempt to repair malformed JSON output using a repair prompt."""
    from utils.llm_payload import extract_json_object, build_model

    payload = extract_json_object(coerce_str(raw_output))
    if payload is not None:
        try:
            note = build_model(SOAPNote, payload, source="deterministic repair")
            if _has_soap_text(note):
                logger.info("Deterministic JSON repair succeeded (no LLM call)")
                return note
        except Exception as exc:
            logger.debug(f"Deterministic schema validation failed: {exc}")

    logger.info("Invoking LLM JSON repair (deterministic extraction failed)")
    repair_prompt = f"""Fix this malformed JSON to match the SOAPNote schema exactly.
Return ONLY corrected JSON.

Malformed output:
{raw_output}

Required: subjective, objective, assessment, plan, icd10_suggestions (list of "CODE - Description")"""

    if model_name:
        llm = get_llm(model_name=model_name, temperature=0.0, num_predict=256)
    else:
        llm = get_llm(mode=mode, temperature=0.0, num_predict=256)
    try:
        response = llm.invoke(repair_prompt)
        content = getattr(response, "content", response)
        payload = extract_json_object(coerce_str(content))
        if payload is None:
            logger.warning("Repair pass did not return parsable JSON")
            return None
        return build_model(SOAPNote, payload, source="repaired scribe output")
    except Exception as exc:
        logger.warning("Repair pass failed: %s", exc)
        return None


def _create_raw_chain(mode: str = "fast", model_name: Optional[str] = None):
    """Create a chain with string output parser for repair."""
    system_prompt = _select_system_prompt(mode)
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", HUMAN_TEMPLATE),
    ])
    num_predict = _num_predict(mode)
    if model_name:
        llm = get_llm(model_name=model_name, temperature=0.05, num_predict=num_predict)
    else:
        llm = get_llm(mode=mode, temperature=0.05, num_predict=num_predict)
    chain = prompt | llm | StrOutputParser()
    return chain


def _filter_retrieved_notes(retrieved_notes: str, patient_context: str) -> str:
    """Filter retrieved notes to only keep content relevant to patient's conditions."""
    if not retrieved_notes or not retrieved_notes.strip():
        return ""

    context_lower = patient_context.lower()
    condition_keywords = []
    for cond in ["diabetes", "hypertension", "htn", "asthma", "copd", "heart failure", "ckd", "allerg", "rhinitis"]:
        if cond in context_lower:
            condition_keywords.append(cond)

    if not condition_keywords:
        logger.info("No condition keywords found in patient context, filtering out all retrieved notes")
        return ""

    logger.info(f"Patient conditions detected: {condition_keywords}")

    notes = retrieved_notes.split("\n\n")
    filtered = []
    for note in notes:
        note_lower = note.lower()
        if any(keyword in note_lower for keyword in condition_keywords):
            filtered.append(note)
            logger.debug(f"Kept note: {note[:80]}...")
        else:
            logger.debug(f"Filtered out note (irrelevant): {note[:80]}...")

    result = "\n\n".join(filtered[:1])
    if len(result) > 200:
        result = result[:200] + "..."

    logger.info(f"Filtered retrieved notes from {len(retrieved_notes)} to {len(result)} chars ({len(filtered)} notes kept)")
    return result


def generate_soap_note(
    patient_context: str,
    retrieved_notes: str,
    chief_complaint: str,
    mode: str = "fast",
    model_name: Optional[str] = None,
    visit_context: Optional[dict] = None,
    specialty: Optional[str] = None,
) -> SOAPNote:
    """Generate a SOAP note from patient context and chief complaint."""
    filtered_notes = _filter_retrieved_notes(retrieved_notes, patient_context)

    chain = create_scribe_chain(mode=mode, model_name=model_name)

    format_instructions = chain.steps[-1].get_format_instructions() if hasattr(chain.steps[-1], 'get_format_instructions') else ""
    visit_block = _render_visit_context(visit_context)
    specialty_block = _render_specialty_guidance(specialty)
    focus_block = _render_focus_block(chief_complaint, visit_context)
    active_system_prompt = _select_system_prompt(mode)
    prompt_size = (
        len(active_system_prompt)
        + len(patient_context)
        + len(filtered_notes)
        + len(chief_complaint)
        + len(visit_block)
        + len(specialty_block)
        + len(focus_block)
        + len(format_instructions)
    )
    logger.info(
        "Scribe Agent prompt size: ~%d chars, mode=%s, rich_visit_context=%s "
        "(fields=%d, %d chars), specialty=%s, focus_anchor=%s",
        prompt_size,
        mode,
        bool(visit_block),
        len(visit_context or {}),
        len(visit_block),
        specialty,
        "acute" if focus_block and "PRIMARY problem" in focus_block else ("chronic" if focus_block else "none"),
    )

    prompt_inputs = {
        "patient_context": patient_context,
        "specialty_guidance": specialty_block,
        "focus_block": focus_block,
        "visit_context_block": visit_block,
        "retrieved_notes": filtered_notes,
        "chief_complaint": chief_complaint,
        "format_instructions": format_instructions,
    }

    try:
        result = chain.invoke(prompt_inputs)
    except Exception as e:
        logger.warning(f"Initial JSON parse failed ({e}), falling back to raw output...")
        result = None

    note = build_model(SOAPNote, result, source="scribe output")
    if _has_soap_text(note):
        return _finalize_scribe_note(
            note, patient_context, chief_complaint, visit_context
        )

    logger.warning("Scribe output had no usable SOAP content, retrying with raw output...")
    raw_output = ""
    try:
        raw_chain = _create_raw_chain(mode=mode, model_name=model_name)
        raw_output = raw_chain.invoke(prompt_inputs)
    except Exception as e:
        logger.warning(f"Raw scribe re-run failed: {e}")

    if raw_output:
        payload = extract_json_object(coerce_str(raw_output))
        if payload is not None:
            raw_note = build_model(SOAPNote, payload, source="raw scribe output")
            if _has_soap_text(raw_note):
                return _finalize_scribe_note(
                    raw_note, patient_context, chief_complaint, visit_context
                )

        repaired = _repair_json_output(coerce_str(raw_output), mode=mode, model_name=model_name)
        if repaired and _has_soap_text(repaired):
            return _finalize_scribe_note(
                repaired, patient_context, chief_complaint, visit_context
            )

    logger.error("Scribe Agent produced no usable SOAP content - returning empty note")
    return _finalize_scribe_note(
        build_model(SOAPNote, {}, source="empty fallback"),
        patient_context, chief_complaint, visit_context,
    )


if __name__ == "__main__":
    from rag.simple_rag import get_vectorstore

    patient = {
        "name": "John Doe",
        "age": 58,
        "gender": "male",
        "conditions": ["Type 2 Diabetes", "Hypertension"],
        "medications": ["Metformin 500mg BID", "Lisinopril 10mg daily"],
        "allergies": ["Penicillin"],
        "last_visit_summary": "Blood pressure 148/92. HbA1c 7.8%. Advised lifestyle changes and medication adherence."
    }

    patient_context = f"""
Patient: {patient['name']}, {patient['age']}yo {patient['gender']}
Conditions: {', '.join(patient['conditions'])}
Medications: {', '.join(patient['medications'])}
Allergies: {', '.join(patient['allergies'])}
Last Visit: {patient['last_visit_summary']}
"""

    vs = get_vectorstore()
    from utils.config import RAG_TOP_K
    retrieved_docs = vs.similarity_search("diabetes hypertension management", k=RAG_TOP_K)
    retrieved_notes = "\n\n".join([doc.page_content for doc in retrieved_docs])

    chief_complaint = "Follow-up for diabetes and hypertension. Reports increased fatigue and occasional dizziness."

    soap = generate_soap_note(patient_context, retrieved_notes, chief_complaint, mode="fast")
    print(soap.model_dump_json(indent=2))