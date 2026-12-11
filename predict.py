"""Inference and explanation engine for job and internship risk assessment."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import joblib

from src.features import (
    AnalysisResult,
    HUMAN_READABLE_REASONS,
    combine_posting_fields,
    compute_heuristic_risk,
    detect_red_flags,
)

DEFAULT_MODEL_PATH = Path("models/job_scam_model.joblib")


def load_model(model_path: Path = DEFAULT_MODEL_PATH):
    """Load trained scikit-learn pipeline from disk."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model not found at '{model_path}'. Run 'python -m src.train' first."
        )
    return joblib.load(model_path)


def risk_level_from_score(score: int) -> str:
    """Map numeric risk score (0-100) to a clear risk label."""
    if score >= 65:
        return "High Risk"
    if score >= 35:
        return "Medium Risk"
    return "Low Risk"


def predict_posting(
    description: str,
    role_title: str = "",
    company_name: str = "",
    recruiter_contact: str = "",
    salary_info: str = "",
    application_notes: str = "",
    model=None,
    model_path: Path = DEFAULT_MODEL_PATH,
) -> AnalysisResult:
    """Evaluate a job/internship posting and return risk score, level, and explanations."""
    combined_text = combine_posting_fields(
        description=description,
        role_title=role_title,
        company_name=company_name,
        recruiter_contact=recruiter_contact,
        salary_info=salary_info,
        application_notes=application_notes,
    )

    clf = model if model is not None else load_model(model_path)
    ml_prob = float(clf.predict_proba([combined_text])[0][1])

    red_flags = detect_red_flags(combined_text)
    heur_score = compute_heuristic_risk(red_flags)

    # Blend ML probability and domain red-flag signals
    blended = 0.60 * ml_prob + 0.40 * heur_score
    if "upfront_fee_or_deposit" in red_flags:
        blended = max(blended, 0.78)

    risk_score = int(round(max(0.0, min(1.0, blended)) * 100))
    risk_level = risk_level_from_score(risk_score)

    explanations: List[str] = []
    triggered_keys: List[str] = list(red_flags.keys())

    for key in triggered_keys:
        matched_terms = ", ".join(f"'{t}'" for t in red_flags[key])
        reason = HUMAN_READABLE_REASONS.get(key, "Suspicious recruitment indicator detected.")
        explanations.append(f"{reason} (Matched: {matched_terms})")

    if not explanations:
        if risk_score >= 35:
            explanations.append(
                "The text shares phrasing patterns seen in suspicious listings despite no explicit keyword match; verify company details independently."
            )
        else:
            explanations.append(
                "No common scam indicators (such as upfront fees, chat-only routing, or unrealistic claims) were detected in the provided details."
            )

    return AnalysisResult(
        risk_score=risk_score,
        risk_level=risk_level,
        ml_probability=round(ml_prob, 4),
        heuristic_score=round(heur_score, 4),
        triggered_flags=triggered_keys,
        explanations=explanations,
    )
