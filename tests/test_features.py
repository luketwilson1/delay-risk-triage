"""Tests for deterministic feature engineering and preprocessing."""

import numpy as np
import pandas as pd
import pytest

from src.features import (
    LEAKAGE_COLUMNS,
    build_preprocessor,
    engineer_features,
    split_features_and_target,
)
from src.generate_data import generate_referrals


def _example_referrals() -> pd.DataFrame:
    """Create two small referrals with hand-calculable feature values."""
    return pd.DataFrame(
        {
            "referral_id": ["REF-1", "REF-2"],
            "patient_id": ["PAT-1", "PAT-2"],
            "age_group": ["35-49", "65+"],
            "diagnosis_category": ["autoimmune", "hematology"],
            "medication": ["Infliximab", "Iron sucrose"],
            "payer": ["Example A", "Example B"],
            "prior_auth_required": [True, False],
            "prior_auth_status": ["not_started", "not_required"],
            "physician_signature_received": [False, True],
            "clinical_notes_received": [True, True],
            "labs_received": [False, True],
            "days_since_referral_received": [9, 1],
            "patient_contact_attempts": [4, 0],
            "missed_patient_calls": [2, 0],
            "referring_office_avg_response_days": [3.0, 1.0],
            "payer_avg_auth_days": [6.0, 4.0],
            "payer_prior_auth_denial_rate": [0.10, 0.05],
            "payer_extra_document_rate": [0.30, 0.10],
            "patient_scheduling_difficulty": ["high", "low"],
            "financial_assistance_needed": [True, False],
            "clinical_priority": ["elevated", "routine"],
            "treatment_delayed": [True, False],
            "delay_days": [4, 0],
        }
    )


def test_engineered_features_match_hand_calculations() -> None:
    """Feature values should follow their documented formulas exactly."""
    raw = _example_referrals()

    featured = engineer_features(raw)

    first = featured.iloc[0]
    assert first["missing_document_count"] == 2
    assert bool(first["has_missing_critical_document"])
    assert bool(first["authorization_blocked"])
    assert first["days_over_expected_auth_time"] == pytest.approx(3.0)
    assert first["contact_failure_rate"] == pytest.approx(0.5)
    assert first["payer_friction_score"] == pytest.approx(54.0)
    assert first["patient_friction_score"] == pytest.approx(82.5)
    assert first["referral_age_bucket"] == "6-10 days"

    second = featured.iloc[1]
    assert second["missing_document_count"] == 0
    assert not bool(second["authorization_blocked"])
    assert second["days_over_expected_auth_time"] == 0
    assert second["contact_failure_rate"] == 0
    assert second["patient_friction_score"] == 0


def test_engineering_does_not_modify_raw_data() -> None:
    """Feature engineering should return a copy and preserve its input."""
    raw = _example_referrals()
    original = raw.copy(deep=True)

    engineer_features(raw)

    pd.testing.assert_frame_equal(raw, original)


def test_model_inputs_exclude_identifiers_and_leakage() -> None:
    """The model table should not include IDs or post-outcome fields."""
    model_inputs, target = split_features_and_target(_example_referrals())

    assert "referral_id" not in model_inputs
    assert "patient_id" not in model_inputs
    assert not set(LEAKAGE_COLUMNS) & set(model_inputs.columns)
    assert target.tolist() == [1, 0]


def test_preprocessor_produces_finite_named_features() -> None:
    """The fitted preprocessor should produce finite, named numeric values."""
    raw = generate_referrals(row_count=250, seed=31)
    model_inputs, _ = split_features_and_target(raw)

    transformed = build_preprocessor().fit_transform(model_inputs)

    assert isinstance(transformed, pd.DataFrame)
    assert transformed.shape[0] == len(raw)
    assert transformed.columns.is_unique
    assert np.isfinite(transformed.to_numpy(dtype=float)).all()


def test_impossible_contact_counts_are_rejected() -> None:
    """Missed calls cannot outnumber total contact attempts."""
    raw = _example_referrals()
    raw.loc[0, "missed_patient_calls"] = 5

    with pytest.raises(ValueError, match="cannot exceed"):
        engineer_features(raw)
