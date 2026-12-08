"""Synthetic document corpus for the CEP prototype.

Generates a heterogeneous set of policy / guideline / protocol / model-card style
documents with explicit temporal metadata (publication date, effective date,
authority, applicability, supersession) so that hybrid RAG, temporal conflict
detection and evidence verification can be exercised end to end.
"""

from __future__ import annotations

from datetime import date
from typing import Any, Dict, List, Optional

from cep_rag.models import Document, Section, Table


def _table(headers: List[str], rows: List[List[str]]) -> Optional[Table]:
    if not headers:
        return None
    return Table(title="Extracted evidence table", headers=list(headers), rows=[list(r) for r in rows])


def build_document(
    doc_id: str,
    title: str,
    version: str,
    doc_type: str,
    authority: str,
    publication_date: Optional[str],
    effective_date: Optional[str],
    applicability: Optional[str] = None,
    supersedes: Optional[str] = None,
    status: str = "active",
    paragraphs: Optional[List[str]] = None,
    table: Optional[Table] = None,
) -> Document:
    return Document(
        doc_id=doc_id,
        title=title,
        version=version,
        doc_type=doc_type,
        source=f"{title}.pdf",
        publication_date=date.fromisoformat(publication_date) if publication_date else None,
        effective_date=date.fromisoformat(effective_date) if effective_date else None,
        authority=authority,
        applicability=applicability,
        supersedes=supersedes,
        status=status,
        sections=[Section(heading=title, content=list(paragraphs or []), table=table)],
    )


def build_synthetic_documents(count: int = 36) -> List[Document]:
    """Build a deterministic synthetic corpus of policy / protocol / model-card documents."""

    docs: List[Document] = []

    def add(doc: Document) -> None:
        docs.append(doc)

    # 1. Cardiac monitoring protocol - version chain
    add(build_document("DOC-0001", "Cardiac Monitoring Protocol", "1.0", "clinical_protocol", "clinical", "2024-01-10", "2024-02-01", "post_op", None,
        paragraphs=[
            "The cardiac monitoring protocol requires weekly review of continuous ECG telemetry for post-operative patients.",
            "Nursing staff must escalate any arrhythmia immediately to the cardiac team.",
        ],
        table=_table(["Patient population", "Monitoring frequency"], [["Post-operative", "Weekly"], ["ICU", "Daily"]]),
    ))
    add(build_document("DOC-0002", "Cardiac Monitoring Protocol", "2.0", "clinical_protocol", "clinical", "2025-06-01", "2025-06-15", "post_op", "DOC-0001",
        paragraphs=[
            "The cardiac monitoring protocol requires daily review of continuous ECG telemetry for post-operative patients.",
            "Nursing staff must escalate any arrhythmia immediately to the cardiac team.",
        ],
        table=_table(["Patient population", "Monitoring frequency"], [["Post-operative", "Daily"], ["ICU", "Daily"]]),
    ))
    add(build_document("DOC-0003", "Cardiac Monitoring Protocol", "3.0", "clinical_protocol", "clinical", "2026-01-10", "2026-02-01", "post_op", "DOC-0002",
        paragraphs=[
            "The cardiac monitoring protocol requires daily review of continuous ECG telemetry with nursing escalation for post-operative patients.",
            "Nursing staff must escalate any arrhythmia immediately to the cardiac team.",
        ],
        table=_table(["Patient population", "Monitoring frequency"], [["Post-operative", "Daily"], ["ICU", "Daily"]]),
    ))

    # 2. Sepsis treatment protocol version chain
    add(build_document("DOC-0004", "Sepsis Treatment Protocol", "1.0", "clinical_protocol", "clinical", "2023-03-01", "2023-03-15", "icu", None,
        paragraphs=["The sepsis treatment protocol recommends intravenous antibiotics within one hour of symptom onset."],
    ))
    add(build_document("DOC-0005", "Sepsis Treatment Protocol", "2.0", "clinical_protocol", "clinical", "2025-09-01", "2025-09-15", "icu", "DOC-0004",
        paragraphs=["The sepsis treatment protocol recommends intravenous antibiotics within thirty minutes of symptom onset."],
    ))

    # 3. Chest X-ray AI model card version chain
    add(build_document("DOC-0006", "Chest X-ray AI Model Card", "1.0", "model_card", "internal", "2024-05-01", "2024-06-01", "radiology", None,
        paragraphs=[
            "The chest X-ray classifier reported an area under the curve of 0.91 with a false positive rate of 0.08.",
            "The model was validated on a retrospective dataset of 40,000 images.",
        ],
    ))
    add(build_document("DOC-0007", "Chest X-ray AI Model Card", "2.0", "model_card", "internal", "2025-11-01", "2025-12-01", "radiology", "DOC-0006",
        paragraphs=[
            "The chest X-ray classifier reported an area under the curve of 0.95 with a false positive rate of 0.03.",
            "The model was validated on a retrospective dataset of 120,000 images with external validation.",
        ],
    ))

    # 4. Data privacy policy version chain
    add(build_document("DOC-0008", "Data Privacy Policy", "1.0", "privacy_policy", "regulatory", "2024-01-01", "2024-01-15", "all", None,
        paragraphs=["Patient data may be used for research only with explicit written consent."],
    ))
    add(build_document("DOC-0009", "Data Privacy Policy", "2.0", "privacy_policy", "regulatory", "2025-03-01", "2025-03-15", "all", "DOC-0008",
        paragraphs=["Patient data may be used for research only with explicit informed consent and an opt-out mechanism."],
    ))

    # 5. AI safety framework version chain
    add(build_document("DOC-0010", "AI Safety Framework", "1.0", "safety_framework", "guideline", "2024-07-01", "2024-07-15", "all", None,
        paragraphs=["High-risk AI systems must maintain human oversight for all diagnostic outputs."],
    ))
    add(build_document("DOC-0011", "AI Safety Framework", "2.0", "safety_framework", "guideline", "2025-08-01", "2025-08-15", "all", "DOC-0010",
        paragraphs=["High-risk AI systems must maintain qualified human oversight for all diagnostic outputs."],
    ))

    # 6. Incident response playbook version chain
    add(build_document("DOC-0012", "AI Incident Response Playbook", "1.0", "incident_playbook", "internal", "2024-04-01", "2024-04-15", "all", None,
        paragraphs=["AI system incidents must be reported to the data protection officer within 24 hours."],
    ))
    add(build_document("DOC-0013", "AI Incident Response Playbook", "2.0", "incident_playbook", "internal", "2025-05-01", "2025-05-15", "all", "DOC-0012",
        paragraphs=["AI system incidents must be reported to the data protection officer within 72 hours."],
    ))

    # 7. FDA 510(k) guidance
    add(build_document("DOC-0014", "FDA 510(k) Submission Guidance", "1.0", "regulatory", "regulatory", "2023-11-01", "2023-11-15", "device", None,
        paragraphs=["Device changes require a new 510(k) submission when the change affects patient safety or device performance."],
    ))

    # 8. HIPAA security rule update
    add(build_document("DOC-0015", "HIPAA Security Rule Compliance Update", "1.0", "regulatory", "regulatory", "2024-02-15", "2024-03-01", "all", None,
        paragraphs=["Covered entities must conduct annual risk assessments and maintain audit controls for electronic protected health information."],
    ))

    # 9. Clinical decision support integration guideline
    add(build_document("DOC-0016", "Clinical Decision Support Integration Guideline", "1.0", "guideline", "guideline", "2024-09-01", "2024-09-15", "all", None,
        paragraphs=["Clinical decision support tools must display the evidence source for each generated recommendation."],
    ))

    # 10. Radiology imaging protocol
    add(build_document("DOC-0017", "Radiology Imaging Protocol", "1.0", "clinical_protocol", "clinical", "2024-05-20", "2024-06-01", "imaging", None,
        paragraphs=["CT scans require intravenous contrast only when the patient history of contrast allergy is unknown."],
    ))

    # 11. Medication dosing protocol version chain
    add(build_document("DOC-0018", "Medication Dosing Protocol", "1.0", "clinical_protocol", "clinical", "2023-08-01", "2023-08-15", "inpatient", None,
        paragraphs=["The medication dosing protocol limits opioid doses to 80 mg morphine equivalent per dose for post-operative pain."],
    ))
    add(build_document("DOC-0019", "Medication Dosing Protocol", "2.0", "clinical_protocol", "clinical", "2025-07-01", "2025-07-15", "inpatient", "DOC-0018",
        paragraphs=["The medication dosing protocol limits opioid doses to 40 mg morphine equivalent per dose for post-operative pain."],
    ))

    # 12. Emergency triage protocol
    add(build_document("DOC-0020", "Emergency Triage Protocol", "1.0", "clinical_protocol", "clinical", "2024-01-25", "2024-02-01", "emergency", None,
        paragraphs=["Emergency triage assigns acuity band 1 patients a target time of 10 minutes for critical interventions."],
    ))

    # 13. Mental health screening guideline
    add(build_document("DOC-0021", "Mental Health Screening Guideline", "1.0", "guideline", "guideline", "2025-02-10", "2025-03-01", "behavioral", None,
        paragraphs=["Mental health screening tools must include a follow-up evaluation for any positive result within two weeks."],
    ))

    # 14. Genomic interpretation standard
    add(build_document("DOC-0022", "Genomic Interpretation Reporting Standard", "1.0", "clinical_protocol", "clinical", "2024-10-05", "2024-11-01", "genomics", None,
        paragraphs=["Clinician reported genetic variants require ACMG classification before inclusion in clinical reports."],
    ))

    # 15. Clinical documentation standard
    add(build_document("DOC-0023", "Clinical Documentation Standards", "1.0", "internal", "internal", "2024-06-15", "2024-07-01", "all", None,
        paragraphs=["Clinical notes must record the date of the encounter and the source of the clinical decision."],
    ))

    # 16. Hospital AI governance policy version chain
    add(build_document("DOC-0024", "Hospital AI Governance Policy", "1.0", "policy", "internal", "2024-03-01", "2024-03-20", "all", None,
        paragraphs=["Hospital AI governance requires a documented review board approval before clinical deployment."],
    ))
    add(build_document("DOC-0025", "Hospital AI Governance Policy", "2.0", "policy", "internal", "2025-04-01", "2025-04-10", "all", "DOC-0024",
        paragraphs=["Hospital AI governance requires a documented review board approval, post-market monitoring and a fallback plan before clinical deployment."],
    ))

    # 17. Clinical trial data management SOP
    add(build_document("DOC-0026", "Clinical Trial Data Management SOP", "1.0", "internal", "internal", "2024-05-12", "2024-06-01", "trials", None,
        paragraphs=["Clinical trial data must be captured with source verification and locked at the end of each audit window."],
    ))

    # 18. Clinical NLP extraction guideline
    add(build_document("DOC-0027", "Clinical NLP Extraction Guideline", "1.0", "guideline", "guideline", "2025-01-20", "2025-02-01", "nlp", None,
        paragraphs=["Clinical NLP extraction must preserve negation and temporal expressions in extracted findings."],
    ))

    # 19. Radiology safety protocol
    add(build_document("DOC-0028", "Radiology Radiation Safety Protocol", "1.0", "clinical_protocol", "clinical", "2024-02-20", "2024-03-01", "imaging", None,
        paragraphs=["The radiology radiation safety protocol caps the cumulative dose at 50 mSv per year for diagnostic CT."],
    ))

    # 20. Clinical alert fatigue management
    add(build_document("DOC-0029", "Clinical Alert Fatigue Management Policy", "1.0", "policy", "internal", "2025-06-15", "2025-07-01", "all", None,
        paragraphs=["Clinical alert fatigue management limits non-critical alerts to 1 per patient per shift."],
    ))

    # 21. Clinical outcome registry reporting
    add(build_document("DOC-0030", "Clinical Outcome Registry Reporting Standard", "1.0", "regulatory", "regulatory", "2024-09-30", "2024-10-15", "trials", None,
        paragraphs=["Clinical outcome registries must report the source document identifier for each recorded event."],
    ))

    # 22. Clinical decision support version chain
    add(build_document("DOC-0031", "Clinical Decision Support Tool Specification", "1.0", "clinical_protocol", "clinical", "2024-12-01", "2024-12-15", "cds", None,
        paragraphs=["The clinical decision support tool must retrieve the current version of referenced protocols at query time."],
    ))
    add(build_document("DOC-0032", "Clinical Decision Support Tool Specification", "2.0", "clinical_protocol", "clinical", "2026-03-01", "2026-03-15", "cds", "DOC-0031",
        paragraphs=["The clinical decision support tool must retrieve the current version of referenced protocols at query time and display temporal metadata."],
    ))

    # 23. Clinical AI procurement checklist
    add(build_document("DOC-0033", "Clinical AI Procurement Checklist", "1.0", "checklist", "regulatory", "2025-05-20", "2025-06-01", "all", None,
        paragraphs=["The clinical AI procurement checklist requires evidence of validation and a documented rollback plan."],
    ))

    # 24. Clinical research ethics notification
    add(build_document("DOC-0034", "Clinical Research Ethics Notification Standard", "1.0", "regulatory", "regulatory", "2024-07-11", "2024-08-01", "trials", None,
        paragraphs=["Clinical research ethics notifications must include the study identifier and the data use limitation."],
    ))

    # 25. Clinical handover protocol
    add(build_document("DOC-0035", "Clinical Handover Protocol", "1.0", "clinical_protocol", "clinical", "2024-08-19", "2024-09-01", "inpatient", None,
        paragraphs=["Clinical handover must occur at shift change and include pending alerts and task context."],
    ))

    # 26. Clinical lab reference ranges
    add(build_document("DOC-0036", "Clinical Lab Reference Ranges", "1.0", "clinical_protocol", "clinical", "2024-04-22", "2024-05-01", "lab", None,
        paragraphs=["Clinical lab reference ranges must be versioned with the specimen collection date."],
    ))

    while len(docs) < max(count, len(docs)):
        add(
            build_document(
                f"DOC-{len(docs) + 1:04d}",
                "Clinical Documentation Addendum",
                "1.0",
                "internal",
                "internal",
                "2025-09-09",
                "2025-09-20",
                "all",
                None,
                paragraphs=["This addendum documents supplementary clinical documentation requirements."],
            )
        )

    return docs
