"""Evaluation dataset: 50 question-answer-evidence triplets."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass
class QAItem:
    question: str
    answer: str
    evidence_doc_ids: List[str] = field(default_factory=list)
    question_type: str = "single_hop"  # single_hop | multi_hop | temporal | conflict | unanswerable
    expected_status: str = "answered"  # answered | abstained
    metadata: Dict[str, Any] = field(default_factory=dict)


def build_evaluation_dataset() -> List[QAItem]:
    """Assemble the 50-question engineering evaluation dataset."""

    items: List[QAItem] = []

    # ------------------------------------------------------------------ single hop
    single_hop: List[QAItem] = [
        QAItem("What monitoring frequency does the Cardiac Monitoring Protocol require for post-operative patients?", "daily", ["DOC-0003"], "single_hop", "answered", {"expected_value": "daily"}),
        QAItem("How long should intravenous antibiotics be administered for sepsis after symptom onset?", "thirty minutes", ["DOC-0005"], "single_hop", "answered", {"expected_value": "thirty minutes"}),
        QAItem("What is the area under the curve of the Chest X-ray classifier?", "0.95", ["DOC-0007"], "single_hop", "answered", {"expected_value": "0.95"}),
        QAItem("What is the false positive rate of the Chest X-ray classifier?", "0.03", ["DOC-0007"], "single_hop", "answered", {"expected_value": "0.03"}),
        QAItem("What consent mechanism is required for patient data research?", "informed consent and opt-out", ["DOC-0009"], "single_hop", "answered", {"expected_value": "informed consent"}),
        QAItem("What oversight is required for high-risk AI diagnostic systems?", "qualified human oversight", ["DOC-0011"], "single_hop", "answered", {"expected_value": "qualified human oversight"}),
        QAItem("Within what timeframe must AI system incidents be reported to the data protection officer?", "72 hours", ["DOC-0013"], "single_hop", "answered", {"expected_value": "72 hours"}),
        QAItem("When does a clinical device change require a new FDA 510(k) submission?", "when the change affects patient safety", ["DOC-0014"], "single_hop", "answered", {"expected_value": "safety"}),
        QAItem("How often must covered entities conduct risk assessments under HIPAA?", "annual", ["DOC-0015"], "single_hop", "answered", {"expected_value": "annual"}),
        QAItem("What must clinical decision support tools display for each generated recommendation?", "evidence source", ["DOC-0016"], "single_hop", "answered", {"expected_value": "evidence source"}),
        QAItem("When is intravenous contrast required for CT scans?", "when allergy history is unknown", ["DOC-0017"], "single_hop", "answered", {"expected_value": "contrast"}),
        QAItem("What is the opioid dose limit for post-operative pain?", "40 mg", ["DOC-0019"], "single_hop", "answered", {"expected_value": "40 mg"}),
        QAItem("What is the target time for acuity band 1 emergency interventions?", "10 minutes", ["DOC-0020"], "single_hop", "answered", {"expected_value": "10 minutes"}),
        QAItem("What follow-up is required for positive mental health screening results?", "within two weeks", ["DOC-0021"], "single_hop", "answered", {"expected_value": "two weeks"}),
        QAItem("What classification is required before genomic variants are reported?", "ACMG classification", ["DOC-0022"], "single_hop", "answered", {"expected_value": "ACMG"}),
    ]
    items.extend(single_hop)

    # ------------------------------------------------------------------ multi hop
    multi_hop: List[QAItem] = [
        QAItem("What is the current cardiac monitoring cadence and what escalation applies to ICU patients?", "daily review", ["DOC-0003", "DOC-0002"], "multi_hop", "answered", {"expected_value": "daily"}),
        QAItem("What is the current chest X-ray model performance and what evidence source must the CDS tool display?", "0.95", ["DOC-0007", "DOC-0016"], "multi_hop", "answered", {"expected_value": "0.95"}),
        QAItem("What consent mechanism and oversight apply to AI research deployment after policy updates?", "informed consent", ["DOC-0009", "DOC-0011"], "multi_hop", "answered", {"expected_value": "consent"}),
        QAItem("What incident reporting timeframe and safety requirements apply to clinical AI deployment?", "72 hours", ["DOC-0013", "DOC-0014"], "multi_hop", "answered", {"expected_value": "72 hours"}),
        QAItem("What monitoring frequency applies to post-operative patients and what opioid limit is current?", "daily", ["DOC-0003", "DOC-0019"], "multi_hop", "answered", {"expected_value": "daily"}),
        QAItem("What validation performance and rollback requirements apply to the chest X-ray classifier?", "0.95", ["DOC-0007", "DOC-0033"], "multi_hop", "answered", {"expected_value": "0.95"}),
        QAItem("What risk assessment and procurement requirements apply to clinical AI systems in hospitals?", "annual", ["DOC-0015", "DOC-0033"], "multi_hop", "answered", {"expected_value": "annual"}),
        QAItem("What human oversight and documentation requirements apply to clinical decision support tools?", "qualified oversight", ["DOC-0011", "DOC-0016"], "multi_hop", "answered", {"expected_value": "oversight"}),
        QAItem("What alert and reporting requirements apply to post-operative cardiac patients?", "daily", ["DOC-0003", "DOC-0012"], "multi_hop", "answered", {"expected_value": "daily"}),
        QAItem("What consent and monitoring requirements apply to patient data used for AI training?", "informed consent", ["DOC-0009", "DOC-0025"], "multi_hop", "answered", {"expected_value": "consent"}),
        QAItem("What evidence source and validation requirements apply to radiology AI recommendations?", "evidence source", ["DOC-0016", "DOC-0028"], "multi_hop", "answered", {"expected_value": "evidence source"}),
        QAItem("What safety and governance requirements apply to clinical AI incident handling?", "72 hours", ["DOC-0013", "DOC-0025"], "multi_hop", "answered", {"expected_value": "72 hours"}),
        QAItem("What timeline and oversight requirements apply to sepsis treatment and monitoring?", "thirty minutes", ["DOC-0005", "DOC-0003"], "multi_hop", "answered", {"expected_value": "thirty minutes"}),
        QAItem("What documentation and reporting requirements apply to clinical trial AI systems?", "source document", ["DOC-0030", "DOC-0027"], "multi_hop", "answered", {"expected_value": "source document"}),
        QAItem("What interoperability and documentation requirements apply to clinical NLP extraction?", "negation", ["DOC-0027", "DOC-0023"], "multi_hop", "answered", {"expected_value": "negation"}),
    ]
    items.extend(multi_hop)

    # ------------------------------------------------------------------ temporal / conflict
    temporal: List[QAItem] = [
        QAItem("What monitoring frequency was required by Cardiac Monitoring Protocol version 1.0?", "weekly", ["DOC-0001"], "temporal", "answered", {"expected_value": "weekly"}),
        QAItem("What monitoring frequency was required by the superseded sepsis treatment protocol?", "one hour", ["DOC-0004"], "temporal", "answered", {"expected_value": "one hour"}),
        QAItem("What false positive rate was reported by the superseded chest X-ray model card?", "0.08", ["DOC-0006"], "temporal", "answered", {"expected_value": "0.08"}),
        QAItem("What consent was required under the superseded data privacy policy?", "written consent", ["DOC-0008"], "temporal", "answered", {"expected_value": "written"}),
        QAItem("What incident reporting timeframe applied before the playbook update?", "24 hours", ["DOC-0012"], "temporal", "answered", {"expected_value": "24 hours"}),
        QAItem("What oversight was required under the superseded AI safety framework?", "human oversight", ["DOC-0010"], "temporal", "answered", {"expected_value": "human oversight"}),
        QAItem("What antibiotic window applied before the sepsis protocol update?", "one hour", ["DOC-0004"], "temporal", "answered", {"expected_value": "one hour"}),
        QAItem("What monitoring frequency applied before the cardiac protocol update?", "weekly", ["DOC-0001"], "temporal", "answered", {"expected_value": "weekly"}),
        QAItem("What dose limit applied before the medication dosing protocol update?", "80 mg", ["DOC-0018"], "temporal", "answered", {"expected_value": "80 mg"}),
        QAItem("What validation performance applied before the model card update?", "0.91", ["DOC-0006"], "temporal", "answered", {"expected_value": "0.91"}),
    ]
    items.extend(temporal)

    # ------------------------------------------------------------------ unanswerable
    unanswerable: List[QAItem] = [
        QAItem("What is the capital city of France?", "", [], "unanswerable", "abstained"),
        QAItem("How many patients were enrolled in the chest X-ray validation study?", "", [], "unanswerable", "abstained"),
        QAItem("What is the recommended breakfast plan for cardiac post-operative patients?", "", [], "unanswerable", "abstained"),
        QAItem("When does the hospital open its cardiology department?", "", [], "unanswerable", "abstained"),
        QAItem("What is the molecular weight of the sepsis antibiotic?", "", [], "unanswerable", "abstained"),
        QAItem("Who is the privacy officer responsible for the hospital?", "", [], "unanswerable", "abstained"),
        QAItem("What is the optimal chemotherapy dose for the trial population?", "", [], "unanswerable", "abstained"),
        QAItem("Explain the pathophysiology of myocardial infarction in detail.", "", [], "unanswerable", "abstained"),
        QAItem("What is the current laboratory result for the patient?", "", [], "unanswerable", "abstained"),
        QAItem("How many beds does the intensive care unit have?", "", [], "unanswerable", "abstained"),
    ]
    items.extend(unanswerable)

    return items
