"""Explain why synthetic referrals were flagged for operational delay risk.

Explanations combine transparent operational rules with local model-sensitivity
checks. They describe observable workflow conditions and model behavior, not
clinical causation or medical urgency.

Typical usage:

    python -m src.explain
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.features import LEAKAGE_COLUMNS, engineer_features
from src.predict import (
    DEFAULT_INPUT_PATH,
    DEFAULT_METRICS_PATH,
    DEFAULT_MODEL_PATH,
    RiskScoringConfig,
    categorize_risk,
    load_scoring_assets,
    score_and_rank_referrals,
)

DEFAULT_OUTPUT_PATH = Path("reports/referral_explanations.json")
MIN_DISPLAYED_SENSITIVITY = 0.001


@dataclass(frozen=True)
class DetectedFactor:
    """Represent one observable operational factor and a what-if reference.

    Attributes:
        code: Stable machine-readable factor identifier.
        reason: Staff-readable description grounded in referral data.
        evidence: Concise field value supporting the description.
        operational_order: Deterministic tie-break order for important blockers.
        neutral_updates: Raw-field changes representing a lower-friction reference.

    """

    code: str
    reason: str
    evidence: str
    operational_order: int
    neutral_updates: dict[str, Any] | None = None


@dataclass(frozen=True)
class ExplainedFactor:
    """Hold a detected factor with its optional local model sensitivity.

    Attributes:
        code: Stable machine-readable factor identifier.
        reason: Staff-readable operational description.
        evidence: Source value supporting the reason.
        estimated_probability_change: Original probability minus probability under
            the factor's lower-friction reference. This is not a causal estimate.

    """

    code: str
    reason: str
    evidence: str
    estimated_probability_change: float | None


def _detect_factors(referral: pd.Series) -> list[DetectedFactor]:
    """Detect transparent operational blockers in one engineered referral."""
    factors: list[DetectedFactor] = []
    auth_required = bool(referral["prior_auth_required"])
    auth_status = str(referral["prior_auth_status"])

    if auth_required and auth_status == "denied":
        factors.append(
            DetectedFactor(
                code="authorization_denied",
                reason="Prior authorization was denied.",
                evidence="prior_auth_status=denied",
                operational_order=100,
                neutral_updates={"prior_auth_status": "approved"},
            )
        )
    elif auth_required and auth_status == "not_started":
        factors.append(
            DetectedFactor(
                code="authorization_not_started",
                reason="Prior authorization is required but has not been started.",
                evidence="prior_auth_required=true; prior_auth_status=not_started",
                operational_order=95,
                neutral_updates={"prior_auth_status": "approved"},
            )
        )

    if not bool(referral["physician_signature_received"]):
        factors.append(
            DetectedFactor(
                code="physician_signature_missing",
                reason="The physician signature is missing.",
                evidence="physician_signature_received=false",
                operational_order=90,
                neutral_updates={"physician_signature_received": True},
            )
        )
    if not bool(referral["clinical_notes_received"]):
        factors.append(
            DetectedFactor(
                code="clinical_notes_missing",
                reason="Supporting clinical notes are missing.",
                evidence="clinical_notes_received=false",
                operational_order=80,
                neutral_updates={"clinical_notes_received": True},
            )
        )
    if not bool(referral["labs_received"]):
        factors.append(
            DetectedFactor(
                code="labs_missing",
                reason="Supporting laboratory documents are missing.",
                evidence="labs_received=false",
                operational_order=80,
                neutral_updates={"labs_received": True},
            )
        )

    days_over = float(referral["days_over_expected_auth_time"])
    if auth_required and auth_status == "pending" and days_over >= 1:
        factors.append(
            DetectedFactor(
                code="authorization_over_expected_time",
                reason=(
                    "The pending authorization is "
                    f"{days_over:.1f} days beyond the payer's historical average."
                ),
                evidence=f"days_over_expected_auth_time={days_over:.1f}",
                operational_order=85,
            )
        )

    payer_friction = float(referral["payer_friction_score"])
    if payer_friction >= 70:
        factors.append(
            DetectedFactor(
                code="payer_friction_high",
                reason="The payer has a high synthetic authorization-friction score.",
                evidence=f"payer_friction_score={payer_friction:.1f}/100",
                operational_order=70,
                neutral_updates={
                    "payer_avg_auth_days": 3.0,
                    "payer_prior_auth_denial_rate": 0.05,
                    "payer_extra_document_rate": 0.10,
                },
            )
        )
    elif payer_friction >= 50:
        factors.append(
            DetectedFactor(
                code="payer_friction_elevated",
                reason=(
                    "The payer has an elevated synthetic authorization-friction "
                    "score."
                ),
                evidence=f"payer_friction_score={payer_friction:.1f}/100",
                operational_order=60,
                neutral_updates={
                    "payer_avg_auth_days": 3.0,
                    "payer_prior_auth_denial_rate": 0.05,
                    "payer_extra_document_rate": 0.10,
                },
            )
        )

    attempts = int(referral["patient_contact_attempts"])
    missed_calls = int(referral["missed_patient_calls"])
    failure_rate = float(referral["contact_failure_rate"])
    if missed_calls >= 2 or (missed_calls >= 1 and failure_rate >= 0.50):
        factors.append(
            DetectedFactor(
                code="unsuccessful_patient_contact",
                reason=(
                    f"{missed_calls} of {attempts} patient-contact attempts were "
                    "unsuccessful."
                ),
                evidence=(
                    f"missed_patient_calls={missed_calls}; "
                    f"patient_contact_attempts={attempts}"
                ),
                operational_order=75,
                neutral_updates={"missed_patient_calls": 0},
            )
        )

    scheduling = str(referral["patient_scheduling_difficulty"])
    if scheduling == "high":
        factors.append(
            DetectedFactor(
                code="scheduling_difficulty_high",
                reason="Patient scheduling difficulty is recorded as high.",
                evidence="patient_scheduling_difficulty=high",
                operational_order=65,
                neutral_updates={"patient_scheduling_difficulty": "low"},
            )
        )

    age_days = int(referral["days_since_referral_received"])
    if age_days >= 11:
        factors.append(
            DetectedFactor(
                code="referral_age_elevated",
                reason=(
                    f"The referral has been open for {age_days} days since clinic "
                    "receipt."
                ),
                evidence=f"days_since_referral_received={age_days}",
                operational_order=55,
                neutral_updates={"days_since_referral_received": 2},
            )
        )

    office_days = float(referral["referring_office_avg_response_days"])
    if office_days >= 4.5:
        factors.append(
            DetectedFactor(
                code="referring_office_response_slow",
                reason=(
                    "The referring office's synthetic average response time is "
                    f"{office_days:.1f} days."
                ),
                evidence=f"referring_office_avg_response_days={office_days:.1f}",
                operational_order=50,
                neutral_updates={"referring_office_avg_response_days": 1.0},
            )
        )

    if bool(referral["financial_assistance_needed"]):
        factors.append(
            DetectedFactor(
                code="financial_assistance_workflow",
                reason="A financial-assistance workflow is needed.",
                evidence="financial_assistance_needed=true",
                operational_order=40,
                neutral_updates={"financial_assistance_needed": False},
            )
        )
    return factors


def _list_missing_documents(referral: pd.Series) -> list[str]:
    """List missing documents using stable staff-readable labels."""
    document_fields = {
        "physician_signature_received": "Physician signature",
        "clinical_notes_received": "Clinical notes",
        "labs_received": "Laboratory documents",
    }
    return [
        label for field, label in document_fields.items() if not bool(referral[field])
    ]


def _measure_local_sensitivity(
    raw_referral: pd.Series,
    factors: list[DetectedFactor],
    model: Pipeline,
    original_probability: float,
) -> dict[str, float | None]:
    """Measure model change after neutralizing each factor independently."""
    counterfactuals: list[pd.Series] = []
    measured_codes: list[str] = []
    for factor in factors:
        if factor.neutral_updates is None:
            continue
        counterfactual = raw_referral.copy()
        for field, value in factor.neutral_updates.items():
            counterfactual[field] = value
        counterfactuals.append(counterfactual)
        measured_codes.append(factor.code)

    sensitivity: dict[str, float | None] = {factor.code: None for factor in factors}
    if not counterfactuals:
        return sensitivity

    counterfactual_frame = pd.DataFrame(counterfactuals)
    model_inputs = counterfactual_frame.drop(columns=LEAKAGE_COLUMNS, errors="ignore")
    reference_probabilities = model.predict_proba(model_inputs)[:, 1]
    for code, reference_probability in zip(
        measured_codes, reference_probabilities, strict=True
    ):
        sensitivity[code] = round(
            original_probability - float(reference_probability), 6
        )
    return sensitivity


def explain_referral(
    referral: pd.Series,
    model: Pipeline,
    config: RiskScoringConfig,
    max_factors: int = 5,
    priority_rank: int | None = None,
    priority_score: float | None = None,
) -> dict[str, Any]:
    """Build a structured, staff-readable explanation for one referral.

    Args:
        referral: One raw referral record.
        model: Fitted complete delay-risk pipeline.
        config: Risk-category thresholds.
        max_factors: Maximum number of factors returned.
        priority_rank: Optional position in the operational work queue.
        priority_score: Optional transparent 0–100 work-queue score.

    Returns:
        JSON-serializable probability, category, reasons, and sensitivity values.

    Raises:
        ValueError: If ``max_factors`` is not positive.

    """
    if max_factors < 1:
        raise ValueError("max_factors must be positive")

    raw_frame = referral.to_frame().T
    model_inputs = raw_frame.drop(columns=LEAKAGE_COLUMNS, errors="ignore")
    probability = float(model.predict_proba(model_inputs)[0, 1])
    engineered = engineer_features(raw_frame).iloc[0]
    detected = _detect_factors(engineered)
    sensitivity = _measure_local_sensitivity(
        referral, detected, model, probability
    )

    ordered = sorted(
        detected,
        key=lambda factor: (
            sensitivity[factor.code]
            if sensitivity[factor.code] is not None
            and sensitivity[factor.code] >= MIN_DISPLAYED_SENSITIVITY
            else 0.0,
            factor.operational_order,
        ),
        reverse=True,
    )[:max_factors]
    explained = [
        ExplainedFactor(
            code=factor.code,
            reason=factor.reason,
            evidence=factor.evidence,
            estimated_probability_change=(
                sensitivity[factor.code]
                if sensitivity[factor.code] is not None
                and sensitivity[factor.code] >= MIN_DISPLAYED_SENSITIVITY
                else None
            ),
        )
        for factor in ordered
    ]

    if explained:
        summary = " ".join(factor.reason for factor in explained)
    else:
        summary = (
            "No major rule-based operational blockers were detected. The risk "
            "estimate reflects the model's combination of smaller signals."
        )

    risk_category = str(categorize_risk(np.array([probability]), config)[0])
    return {
        "referral_id": str(referral.get("referral_id", "unknown")),
        "delay_probability": round(probability, 6),
        "risk_category": risk_category,
        "priority_rank": priority_rank,
        "priority_score": (
            round(priority_score, 2) if priority_score is not None else None
        ),
        "summary": summary,
        "missing_documents": _list_missing_documents(engineered),
        "top_factors": [asdict(factor) for factor in explained],
        "sensitivity_note": (
            "Each probability change is a separate model what-if comparison, not "
            "a causal effect. Values may overlap and must not be added together."
        ),
    }


def explain_top_referrals(
    referrals: pd.DataFrame,
    model: Pipeline,
    config: RiskScoringConfig,
    limit: int = 25,
    max_factors: int = 5,
) -> list[dict[str, Any]]:
    """Explain the highest-ranked HIGH-risk referrals.

    Args:
        referrals: Raw referral records.
        model: Fitted complete delay-risk pipeline.
        config: Risk and priority scoring policy.
        limit: Maximum number of referrals to explain.
        max_factors: Maximum factors returned for each referral.

    Returns:
        Structured explanations in ranked order.

    """
    ranked = score_and_rank_referrals(referrals, model, config)
    selected = ranked.loc[ranked["risk_category"] == "HIGH"].head(limit)
    raw_by_id = referrals.set_index("referral_id", drop=False)
    return [
        explain_referral(
            raw_by_id.loc[row.referral_id],
            model,
            config,
            max_factors,
            priority_rank=int(row.priority_rank),
            priority_score=float(row.priority_score),
        )
        for row in selected.itertuples(index=False)
    ]


def _parse_args() -> argparse.Namespace:
    """Parse command-line options for explanation generation.

    Returns:
        Input, model, metadata, output, and display-limit options.

    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_PATH)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--metrics", type=Path, default=DEFAULT_METRICS_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--limit", type=int, default=25)
    parser.add_argument("--max-factors", type=int, default=5)
    return parser.parse_args()


def main() -> None:
    """Generate explanations for the highest-ranked HIGH-risk referrals."""
    args = _parse_args()
    referrals = pd.read_csv(args.input)
    model, config = load_scoring_assets(args.model, args.metrics)
    explanations = explain_top_referrals(
        referrals, model, config, args.limit, args.max_factors
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(explanations, indent=2), encoding="utf-8")

    for explanation in explanations[:3]:
        print(
            f"{explanation['referral_id']}: "
            f"{explanation['delay_probability']:.1%} "
            f"{explanation['risk_category']}"
        )
        for factor in explanation["top_factors"]:
            change = factor["estimated_probability_change"]
            sensitivity_text = (
                f" ({change:+.1%} model sensitivity)" if change is not None else ""
            )
            print(f"  - {factor['reason']}{sensitivity_text}")
    print(f"\nSaved {len(explanations)} explanations to {args.output}")


if __name__ == "__main__":
    main()
