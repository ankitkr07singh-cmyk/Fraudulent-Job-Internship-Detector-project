"""Feature extraction and red-flag detection for recruitment postings."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List


RED_FLAG_PATTERNS: Dict[str, List[str]] = {
    "upfront_fee_or_deposit": [
        r"\b(registration|training|joining|security|onboarding|processing|activation)\s+(fee|deposit|payment|charge)\b",
        r"\bpay\s+(a\s+)?(fee|deposit|amount|inr|rs\.?|\$)\b",
        r"\brefundable\s+(fee|deposit|amount)\b",
        r"\b(crypto|bitcoin|wire\s+transfer|gift\s+card)\b",
    ],
    "off_platform_chat": [
        r"\btelegram\b",
        r"\bwhatsapp\b",
        r"\bsignal\b",
        r"\b(chat|message|contact|reach\s+out)\s+(only\s+)?(on|via|at)\s+(telegram|whatsapp)\b",
    ],
    "unrealistic_pay_or_no_effort": [
        r"\b(no\s+experience|zero\s+experience|no\s+skills?\s+required|no\s+interview)\b",
        r"\b(earn|make)\s+(up\s+to\s+)?(inr|rs\.?|\$)?\s*[0-9,]+\s*(per\s+(day|week)|daily|weekly|/hr|ph)\b",
        r"\b(copy\s+and\s+paste|data\s+entry|form\s+filling|liking\s+posts|simple\s+tasks?)\b",
        r"\bguaranteed\s+(salary|income|job|offer|placement)\b",
    ],
    "high_pressure_urgency": [
        r"\b(urgent(ly)?\s+hiring|act\s+fast|hurry|limited\s+seats?|expires?\s+(today|tonight)|start\s+tomorrow|instant\s+offer)\b",
        r"!{2,}",
    ],
    "sensitive_info_request": [
        r"\b(passport|aadhaar|aadhar|ssn|social\s+security|bank\s+(account|details)|cvv|pin)\b",
    ],
    "free_email_recruiter": [
        r"@[a-z0-9.-]*?(gmail|yahoo|outlook|hotmail|rediffmail)\.[a-z]{2,}",
    ],
}

HUMAN_READABLE_REASONS: Dict[str, str] = {
    "upfront_fee_or_deposit": "Mentions a registration, training, security, or processing fee/payment—legitimate employers rarely charge candidates to apply or onboard.",
    "off_platform_chat": "Directs applicants to unverified messaging apps (such as Telegram or WhatsApp) instead of official recruitment channels.",
    "unrealistic_pay_or_no_effort": "Combines high or guaranteed pay claims with 'no experience/skills/interview required' or repetitive low-skill tasks.",
    "high_pressure_urgency": "Uses artificial urgency or aggressive punctuation to rush applicants before they verify the role.",
    "sensitive_info_request": "Requests sensitive identity or financial details early in the hiring process.",
    "free_email_recruiter": "Uses a free public email domain rather than an official company domain.",
}


@dataclass
class AnalysisResult:
    """Structured output for a single job/internship evaluation."""

    risk_score: int
    risk_level: str
    ml_probability: float
    heuristic_score: float
    triggered_flags: List[str]
    explanations: List[str]


def normalize_text(text: str) -> str:
    """Lowercase and collapse whitespace for consistent matching and vectorization."""
    cleaned = re.sub(r"\s+", " ", (text or "").strip().lower())
    return cleaned


def combine_posting_fields(
    description: str,
    role_title: str = "",
    company_name: str = "",
    recruiter_contact: str = "",
    salary_info: str = "",
    application_notes: str = "",
) -> str:
    """Combine structured form fields into a single text representation."""
    parts = [
        f"Role: {role_title}" if role_title.strip() else "",
        f"Company: {company_name}" if company_name.strip() else "",
        f"Salary: {salary_info}" if salary_info.strip() else "",
        f"Contact: {recruiter_contact}" if recruiter_contact.strip() else "",
        f"Application: {application_notes}" if application_notes.strip() else "",
        f"Description: {description}" if description.strip() else "",
    ]
    return " | ".join(p for p in parts if p)


def detect_red_flags(text: str) -> Dict[str, List[str]]:
    """Return matched regex snippets grouped by red-flag category."""
    norm = normalize_text(text)
    matches: Dict[str, List[str]] = {}
    for category, patterns in RED_FLAG_PATTERNS.items():
        found: List[str] = []
        for pat in patterns:
            for m in re.finditer(pat, norm, flags=re.IGNORECASE):
                snippet = m.group(0).strip()
                if snippet and snippet not in found:
                    found.append(snippet)
        if found:
            matches[category] = found
    return matches


def compute_heuristic_risk(red_flags: Dict[str, List[str]]) -> float:
    """Compute a normalized [0.0, 1.0] risk contribution from matched red flags."""
    weights = {
        "upfront_fee_or_deposit": 0.45,
        "sensitive_info_request": 0.35,
        "off_platform_chat": 0.25,
        "unrealistic_pay_or_no_effort": 0.25,
        "high_pressure_urgency": 0.15,
        "free_email_recruiter": 0.15,
    }
    raw = sum(weights.get(cat, 0.1) for cat in red_flags)
    return min(1.0, raw)
