"""Generate deterministic operational actions from verified explanation factors.

Recommendations concern administrative workflow only. They do not provide medical
advice, determine coverage, or replace clinical and payer review processes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class RecommendedAction:
    """Represent one transparent operational action.

    Attributes:
        priority: Display order, with lower numbers shown first.
        code: Stable machine-readable action identifier.
        action: Staff-readable workflow instruction.
        reason_code: Explanation factor that triggered the action.

    """

    priority: int
    code: str
    action: str
    reason_code: str


ACTION_RULES: dict[str, tuple[int, str, str]] = {
    "authorization_denied": (
        10,
        "review_authorization_denial",
        "Review the prior-authorization denial and begin the appropriate "
        "resubmission or appeal workflow.",
    ),
    "authorization_not_started": (
        10,
        "start_prior_authorization",
        "Initiate the prior-authorization workflow today.",
    ),
    "authorization_over_expected_time": (
        15,
        "follow_up_pending_authorization",
        "Follow up with the payer on the overdue pending authorization.",
    ),
    "physician_signature_missing": (
        20,
        "request_physician_signature",
        "Contact the referring office for the missing physician signature.",
    ),
    "clinical_notes_missing": (
        20,
        "request_clinical_notes",
        "Request the missing supporting clinical notes from the referring office.",
    ),
    "labs_missing": (
        20,
        "request_laboratory_documents",
        "Request the missing laboratory documents from the referring office.",
    ),
    "unsuccessful_patient_contact": (
        30,
        "continue_patient_outreach",
        "Continue patient outreach using the approved escalation workflow.",
    ),
    "scheduling_difficulty_high": (
        35,
        "resolve_scheduling_barriers",
        "Review scheduling barriers and offer available scheduling support.",
    ),
    "referring_office_response_slow": (
        40,
        "follow_up_referring_office",
        "Follow up with the referring office and monitor for a response.",
    ),
    "financial_assistance_workflow": (
        45,
        "coordinate_financial_assistance",
        "Coordinate the required financial-assistance workflow.",
    ),
    "payer_friction_high": (
        50,
        "monitor_payer_authorization",
        "Monitor this payer authorization closely and follow up early.",
    ),
    "payer_friction_elevated": (
        50,
        "monitor_payer_authorization",
        "Monitor this payer authorization closely and follow up early.",
    ),
    "referral_age_elevated": (
        60,
        "review_aging_referral",
        "Review the aging referral for unresolved workflow blockers today.",
    ),
}


def recommend_actions(explanation: dict[str, Any]) -> list[RecommendedAction]:
    """Map explanation factors to deduplicated operational actions.

    Args:
        explanation: Structured output from ``explain_referral``.

    Returns:
        Actions sorted from highest to lowest operational priority.

    """
    actions_by_code: dict[str, RecommendedAction] = {}
    for factor in explanation.get("top_factors", []):
        reason_code = str(factor.get("code", ""))
        rule = ACTION_RULES.get(reason_code)
        if rule is None:
            continue
        priority, action_code, action_text = rule
        candidate = RecommendedAction(
            priority=priority,
            code=action_code,
            action=action_text,
            reason_code=reason_code,
        )
        existing = actions_by_code.get(action_code)
        if existing is None or candidate.priority < existing.priority:
            actions_by_code[action_code] = candidate

    if not actions_by_code:
        return [
            RecommendedAction(
                priority=100,
                code="review_referral",
                action=(
                    "Review the referral details for workflow blockers and follow "
                    "standard operating procedures."
                ),
                reason_code="no_major_rule_based_factor",
            )
        ]
    return sorted(actions_by_code.values(), key=lambda action: action.priority)
