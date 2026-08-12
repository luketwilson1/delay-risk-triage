"""Tests for risk categorization and transparent referral ranking."""

import numpy as np

from src.generate_data import generate_referrals
from src.predict import (
    RiskScoringConfig,
    calculate_priority_components,
    categorize_risk,
    score_and_rank_referrals,
)


class FixedProbabilityModel:
    """Return predefined probabilities for deterministic ranking tests."""

    def __init__(self, probabilities: list[float]) -> None:
        """Store probabilities returned by the next prediction call."""
        self.probabilities = np.asarray(probabilities, dtype=float)

    def predict_proba(self, inputs: object) -> np.ndarray:
        """Return two-class probabilities aligned with the supplied inputs."""
        row_count = len(inputs)  # type: ignore[arg-type]
        probabilities = self.probabilities[:row_count]
        return np.column_stack([1 - probabilities, probabilities])


def test_risk_category_boundaries_are_inclusive() -> None:
    """Values on medium and high boundaries should enter the higher category."""
    config = RiskScoringConfig(
        medium_risk_threshold=0.30, high_risk_threshold=0.45
    )

    categories = categorize_risk(np.array([0.0, 0.299, 0.30, 0.449, 0.45, 1.0]), config)

    assert categories.tolist() == ["LOW", "LOW", "MEDIUM", "MEDIUM", "HIGH", "HIGH"]


def test_priority_components_sum_to_total_score() -> None:
    """Visible ranking components should reconcile to the priority score."""
    referrals = generate_referrals(row_count=3, seed=91)
    referrals["clinical_priority"] = ["routine", "elevated", "time_sensitive"]
    referrals["days_since_referral_received"] = [0, 7, 14]
    probabilities = np.array([0.50, 0.50, 0.50])

    components = calculate_priority_components(
        referrals, probabilities, RiskScoringConfig()
    )

    summed = components[
        ["delay_risk_component", "urgency_component", "referral_age_component"]
    ].sum(axis=1)
    assert np.allclose(summed, components["priority_score"])
    assert components["priority_score"].tolist() == [32.5, 52.5, 67.5]


def test_scored_referrals_are_ranked_by_priority() -> None:
    """The returned queue should be sorted and assigned consecutive ranks."""
    referrals = generate_referrals(row_count=3, seed=92)
    original_ids = referrals["referral_id"].tolist()
    model = FixedProbabilityModel([0.20, 0.45, 0.80])
    config = RiskScoringConfig(
        medium_risk_threshold=0.30, high_risk_threshold=0.50
    )

    ranked = score_and_rank_referrals(referrals, model, config)

    assert ranked["priority_rank"].tolist() == [1, 2, 3]
    assert ranked["priority_score"].is_monotonic_decreasing
    risk_by_id = ranked.set_index("referral_id")["risk_category"].to_dict()
    assert risk_by_id[original_ids[0]] == "LOW"
    assert risk_by_id[original_ids[1]] == "MEDIUM"
    assert risk_by_id[original_ids[2]] == "HIGH"
    component_total = ranked[
        ["delay_risk_component", "urgency_component", "referral_age_component"]
    ].sum(axis=1)
    assert np.allclose(component_total, ranked["priority_score"])
