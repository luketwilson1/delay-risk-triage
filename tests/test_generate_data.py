"""Tests for the synthetic referral generator."""

from pathlib import Path

import pandas as pd
import pytest

from src.generate_data import generate_referrals, write_dataset

EXPECTED_COLUMNS = [
    "referral_id",
    "patient_id",
    "age_group",
    "diagnosis_category",
    "medication",
    "payer",
    "prior_auth_required",
    "prior_auth_status",
    "physician_signature_received",
    "clinical_notes_received",
    "labs_received",
    "days_since_referral_received",
    "patient_contact_attempts",
    "missed_patient_calls",
    "referring_office_avg_response_days",
    "payer_avg_auth_days",
    "payer_prior_auth_denial_rate",
    "payer_extra_document_rate",
    "patient_scheduling_difficulty",
    "financial_assistance_needed",
    "clinical_priority",
    "treatment_delayed",
    "delay_days",
]


def test_generated_data_has_expected_shape_and_values() -> None:
    """Generated records should satisfy the public schema and invariants."""
    referrals = generate_referrals(row_count=500, seed=7)

    assert referrals.shape == (500, len(EXPECTED_COLUMNS))
    assert referrals.columns.tolist() == EXPECTED_COLUMNS
    assert referrals["referral_id"].is_unique
    assert not referrals.isna().any().any()
    assert referrals["days_since_referral_received"].between(0, 30).all()
    valid_call_counts = (
        referrals["missed_patient_calls"] <= referrals["patient_contact_attempts"]
    )
    assert valid_call_counts.all()
    assert set(referrals["clinical_priority"]) <= {
        "routine",
        "elevated",
        "time_sensitive",
    }
    auth_not_required = referrals.loc[
        ~referrals["prior_auth_required"], "prior_auth_status"
    ]
    assert (auth_not_required == "not_required").all()
    assert (referrals.loc[~referrals["treatment_delayed"], "delay_days"] == 0).all()
    assert (referrals.loc[referrals["treatment_delayed"], "delay_days"] > 0).all()


def test_generation_is_reproducible() -> None:
    """The same row count and seed should generate identical records."""
    first = generate_referrals(row_count=100, seed=19)
    second = generate_referrals(row_count=100, seed=19)

    pd.testing.assert_frame_equal(first, second)


def test_known_operational_blockers_increase_observed_delay_rate() -> None:
    """Designed operational blockers should raise observed delay rates."""
    referrals = generate_referrals(row_count=20_000, seed=23)

    signature_rates = referrals.groupby("physician_signature_received")[
        "treatment_delayed"
    ].mean()
    auth_rates = referrals.groupby("prior_auth_status")["treatment_delayed"].mean()

    assert signature_rates[False] > signature_rates[True]
    assert auth_rates["not_started"] > auth_rates["approved"]


def test_write_dataset_creates_csv(tmp_path: Path) -> None:
    """Writing a dataset should create missing parent folders and a valid CSV."""
    output_path = tmp_path / "nested" / "referrals.csv"

    generated = write_dataset(output_path=output_path, row_count=25, seed=5)
    loaded = pd.read_csv(output_path)

    assert output_path.exists()
    assert len(generated) == len(loaded) == 25


def test_row_count_must_be_positive() -> None:
    """A nonpositive row count should raise a useful validation error."""
    with pytest.raises(ValueError, match="at least 1"):
        generate_referrals(row_count=0)
