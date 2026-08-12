"""Tests for deterministic operational explanations."""

import numpy as np

from src.explain import explain_referral
from src.generate_data import generate_referrals
from src.predict import RiskScoringConfig


class RuleSensitiveModel:
    """Provide predictable probabilities based on a few raw blocker fields."""

    def predict_proba(self, inputs: object) -> np.ndarray:
        """Return probabilities that decrease when test blockers are removed."""
        frame = inputs  # type: ignore[assignment]
        probabilities = np.full(len(frame), 0.20)  # type: ignore[arg-type]
        signature_missing = ~frame["physician_signature_received"].astype(bool)
        auth_not_started = frame["prior_auth_status"] == "not_started"
        probabilities += signature_missing.to_numpy(dtype=float) * 0.25
        probabilities += auth_not_started.to_numpy(dtype=float) * 0.30
        probabilities = np.clip(probabilities, 0, 0.99)
        return np.column_stack([1 - probabilities, probabilities])


def test_explanation_identifies_grounded_blockers() -> None:
    """Detected explanations should correspond to raw referral fields."""
    referral = generate_referrals(row_count=1, seed=101).iloc[0].copy()
    referral["prior_auth_required"] = True
    referral["prior_auth_status"] = "not_started"
    referral["physician_signature_received"] = False
    model = RuleSensitiveModel()

    explanation = explain_referral(
        referral, model, RiskScoringConfig(high_risk_threshold=0.50)
    )

    factors = {factor["code"]: factor for factor in explanation["top_factors"]}
    assert explanation["risk_category"] == "HIGH"
    assert "authorization_not_started" in factors
    assert "physician_signature_missing" in factors
    assert factors["authorization_not_started"][
        "estimated_probability_change"
    ] == 0.30
    assert factors["physician_signature_missing"][
        "estimated_probability_change"
    ] == 0.25
    assert "Physician signature" in explanation["missing_documents"]


def test_explanation_includes_queue_context_when_supplied() -> None:
    """Structured output should retain rank and score for dashboard use."""
    referral = generate_referrals(row_count=1, seed=103).iloc[0].copy()

    explanation = explain_referral(
        referral,
        RuleSensitiveModel(),
        RiskScoringConfig(),
        priority_rank=7,
        priority_score=81.234,
    )

    assert explanation["priority_rank"] == 7
    assert explanation["priority_score"] == 81.23


def test_explanation_falls_back_when_no_major_blocker_exists() -> None:
    """A low-friction referral should receive a noninvented fallback message."""
    referral = generate_referrals(row_count=1, seed=102).iloc[0].copy()
    referral["prior_auth_required"] = False
    referral["prior_auth_status"] = "not_required"
    referral["physician_signature_received"] = True
    referral["clinical_notes_received"] = True
    referral["labs_received"] = True
    referral["payer_avg_auth_days"] = 3.0
    referral["payer_prior_auth_denial_rate"] = 0.05
    referral["payer_extra_document_rate"] = 0.10
    referral["patient_contact_attempts"] = 0
    referral["missed_patient_calls"] = 0
    referral["patient_scheduling_difficulty"] = "low"
    referral["days_since_referral_received"] = 1
    referral["referring_office_avg_response_days"] = 1.0
    referral["financial_assistance_needed"] = False

    explanation = explain_referral(
        referral, RuleSensitiveModel(), RiskScoringConfig()
    )

    assert explanation["top_factors"] == []
    assert "No major rule-based" in explanation["summary"]
