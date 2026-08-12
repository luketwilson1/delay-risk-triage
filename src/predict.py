"""Score and rank active synthetic infusion referrals.

The delay model produces operational-risk probabilities. A separate transparent
ranking policy combines that risk with clinician-provided priority and referral
age. The ranking policy never infers clinical urgency.

Typical usage:

    python -m src.predict
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.features import LEAKAGE_COLUMNS, engineer_features

DEFAULT_INPUT_PATH = Path("data/referrals.csv")
DEFAULT_MODEL_PATH = Path("models/delay_model.pkl")
DEFAULT_METRICS_PATH = Path("reports/model_metrics.json")
DEFAULT_OUTPUT_PATH = Path("reports/ranked_referrals.csv")


@dataclass(frozen=True)
class RiskScoringConfig:
    """Configure risk categories and transparent priority-score weights.

    Attributes:
        medium_risk_threshold: Minimum probability categorized as MEDIUM.
        high_risk_threshold: Validation-tuned attention threshold and minimum
            probability categorized as HIGH.
        delay_risk_weight: Maximum points contributed by model probability.
        urgency_weight: Maximum points contributed by clinician-provided priority.
        referral_age_weight: Maximum points contributed by referral age.
        referral_age_saturation_days: Age at which full referral-age points apply.

    """

    medium_risk_threshold: float = 0.30
    high_risk_threshold: float = 0.50
    delay_risk_weight: float = 65.0
    urgency_weight: float = 25.0
    referral_age_weight: float = 10.0
    referral_age_saturation_days: float = 14.0

    def __post_init__(self) -> None:
        """Validate category ordering and the 100-point weighting policy."""
        if not 0 <= self.medium_risk_threshold < self.high_risk_threshold <= 1:
            raise ValueError("Risk thresholds must satisfy 0 <= medium < high <= 1")
        total_weight = (
            self.delay_risk_weight
            + self.urgency_weight
            + self.referral_age_weight
        )
        if not np.isclose(total_weight, 100.0):
            raise ValueError("Priority score weights must sum to 100")
        if self.referral_age_saturation_days <= 0:
            raise ValueError("Referral age saturation must be positive")


def load_scoring_assets(
    model_path: Path = DEFAULT_MODEL_PATH,
    metrics_path: Path = DEFAULT_METRICS_PATH,
) -> tuple[Pipeline, RiskScoringConfig]:
    """Load the fitted pipeline and validation-tuned scoring configuration.

    Args:
        model_path: Saved joblib model pipeline.
        metrics_path: Training metadata containing the decision threshold.

    Returns:
        The fitted model and risk-scoring configuration.

    """
    model = joblib.load(model_path)
    metadata = json.loads(metrics_path.read_text(encoding="utf-8"))
    high_threshold = float(metadata["decision_threshold"])
    # Preserve a useful MEDIUM band if a future tuned threshold falls below 0.30.
    medium_threshold = min(0.30, high_threshold * 0.75)
    config = RiskScoringConfig(
        medium_risk_threshold=medium_threshold,
        high_risk_threshold=high_threshold,
    )
    return model, config


def categorize_risk(
    probabilities: np.ndarray, config: RiskScoringConfig
) -> np.ndarray:
    """Convert delay probabilities into LOW, MEDIUM, and HIGH categories.

    Args:
        probabilities: One-dimensional delay probabilities.
        config: Risk-category thresholds.

    Returns:
        String category labels aligned with ``probabilities``.

    """
    values = np.asarray(probabilities, dtype=float)
    if ((values < 0) | (values > 1)).any():
        raise ValueError("Delay probabilities must be between zero and one")
    return np.select(
        [
            values >= config.high_risk_threshold,
            values >= config.medium_risk_threshold,
        ],
        ["HIGH", "MEDIUM"],
        default="LOW",
    )


def calculate_priority_components(
    referrals: pd.DataFrame,
    probabilities: np.ndarray,
    config: RiskScoringConfig,
) -> pd.DataFrame:
    """Calculate auditable components of the 100-point priority score.

    Args:
        referrals: Raw referrals with clinician priority and age since receipt.
        probabilities: Model-produced delay probabilities.
        config: Priority-score weights and age saturation.

    Returns:
        Delay-risk, urgency, referral-age, and total priority scores.

    Raises:
        ValueError: If required ranking fields or priority categories are invalid.

    """
    required = {"clinical_priority", "days_since_referral_received"}
    missing = sorted(required - set(referrals.columns))
    if missing:
        missing_text = ", ".join(missing)
        raise ValueError(f"Cannot rank referrals; missing columns: {missing_text}")

    urgency_scale = {"routine": 0.0, "elevated": 0.60, "time_sensitive": 1.0}
    invalid_priorities = sorted(
        set(referrals["clinical_priority"].dropna()) - set(urgency_scale)
    )
    if invalid_priorities:
        raise ValueError(
            "Unknown clinician-provided priority: " + ", ".join(invalid_priorities)
        )

    probability_values = np.asarray(probabilities, dtype=float)
    if len(probability_values) != len(referrals):
        raise ValueError("One delay probability is required for every referral")

    delay_component = probability_values * config.delay_risk_weight
    urgency_component = (
        referrals["clinical_priority"].map(urgency_scale).to_numpy(dtype=float)
        * config.urgency_weight
    )
    referral_age_scale = np.clip(
        referrals["days_since_referral_received"].to_numpy(dtype=float)
        / config.referral_age_saturation_days,
        0,
        1,
    )
    referral_age_component = referral_age_scale * config.referral_age_weight
    rounded_delay_component = np.round(delay_component, 2)
    rounded_urgency_component = np.round(urgency_component, 2)
    rounded_referral_age_component = np.round(referral_age_component, 2)
    priority_score = (
        rounded_delay_component
        + rounded_urgency_component
        + rounded_referral_age_component
    )

    return pd.DataFrame(
        {
            "delay_risk_component": rounded_delay_component,
            "urgency_component": rounded_urgency_component,
            "referral_age_component": rounded_referral_age_component,
            "priority_score": np.round(priority_score, 2),
        },
        index=referrals.index,
    )


def score_and_rank_referrals(
    referrals: pd.DataFrame,
    model: Pipeline,
    config: RiskScoringConfig,
) -> pd.DataFrame:
    """Predict delay risk, calculate priority, and return a ranked work queue.

    Args:
        referrals: Raw active referral records.
        model: Fitted complete delay-risk pipeline.
        config: Risk-category and priority-score policy.

    Returns:
        Referrals sorted from highest to lowest priority with ranks and scores.

    """
    model_inputs = referrals.drop(columns=LEAKAGE_COLUMNS, errors="ignore")
    probabilities = model.predict_proba(model_inputs)[:, 1]
    scored = engineer_features(referrals)
    components = calculate_priority_components(scored, probabilities, config)
    scored = pd.concat([scored, components], axis=1)
    scored["delay_probability"] = np.round(probabilities, 6)
    scored["risk_category"] = categorize_risk(probabilities, config)

    scored = scored.sort_values(
        [
            "priority_score",
            "delay_probability",
            "days_since_referral_received",
        ],
        ascending=False,
        kind="stable",
    ).reset_index(drop=True)
    scored.insert(0, "priority_rank", np.arange(1, len(scored) + 1))
    return scored


def _parse_args() -> argparse.Namespace:
    """Parse command-line options for referral scoring.

    Returns:
        Input, model, metrics, output, and display-limit options.

    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_PATH)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--metrics", type=Path, default=DEFAULT_METRICS_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--limit", type=int, default=10)
    return parser.parse_args()


def main() -> None:
    """Run the complete referral risk-scoring and ranking workflow."""
    args = _parse_args()
    referrals = pd.read_csv(args.input)
    model, config = load_scoring_assets(args.model, args.metrics)
    ranked = score_and_rank_referrals(referrals, model, config)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    ranked.to_csv(args.output, index=False)

    display_columns = [
        "priority_rank",
        "referral_id",
        "delay_probability",
        "risk_category",
        "clinical_priority",
        "days_since_referral_received",
        "priority_score",
    ]
    print(
        ranked[display_columns]
        .head(args.limit)
        .to_string(
            index=False,
            formatters={"delay_probability": lambda value: f"{value:.1%}"},
        )
    )
    print(f"\nHigh-risk threshold: {config.high_risk_threshold:.3f}")
    print(f"Saved {len(ranked):,} ranked referrals to {args.output}")


if __name__ == "__main__":
    main()
