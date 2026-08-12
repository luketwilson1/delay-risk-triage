"""Generate synthetic infusion-referral data for the triage project.

The records created by this module are entirely fictional. Relationships between
fields are deliberately encoded so later modeling exercises have meaningful
patterns to learn. These relationships are educational simulation assumptions,
not empirical or causal healthcare claims.

Typical usage:

    python -m src.generate_data --rows 10000 --seed 42
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_OUTPUT_PATH = Path("data/referrals.csv")


@dataclass(frozen=True)
class PayerProfile:
    """Store synthetic historical operating characteristics for one payer.

    Attributes:
        selection_weight: Relative probability that the payer is selected when
            generating a referral. All payer weights must sum to one.
        average_auth_days: Simulated historical authorization turnaround time.
        prior_auth_denial_rate: Simulated fraction of authorization requests
            denied.
        extra_document_rate: Simulated fraction of requests requiring additional
            documentation.

    """

    selection_weight: float
    average_auth_days: float
    prior_auth_denial_rate: float
    extra_document_rate: float


PAYER_PROFILES = {
    "Harbor Health": PayerProfile(0.26, 3.2, 0.07, 0.12),
    "Pioneer Benefit": PayerProfile(0.22, 5.1, 0.11, 0.21),
    "Summit Care": PayerProfile(0.20, 7.4, 0.16, 0.33),
    "Evergreen Mutual": PayerProfile(0.18, 4.3, 0.09, 0.17),
    "Community Choice": PayerProfile(0.14, 8.6, 0.20, 0.41),
}

MEDICATIONS_BY_DIAGNOSIS = {
    "autoimmune": ("Infliximab", "Vedolizumab"),
    "hematology": ("Iron sucrose", "IVIG"),
    "neurology": ("Natalizumab", "IVIG"),
    "oncology": ("Rituximab", "Pembrolizumab"),
    "osteoporosis": ("Zoledronic acid",),
}

PRIOR_AUTH_PROBABILITY = {
    "Infliximab": 0.94,
    "Vedolizumab": 0.92,
    "Iron sucrose": 0.48,
    "IVIG": 0.96,
    "Natalizumab": 0.93,
    "Rituximab": 0.90,
    "Pembrolizumab": 0.95,
    "Zoledronic acid": 0.62,
}


def _sigmoid(values: np.ndarray) -> np.ndarray:
    """Convert arbitrary scores into probabilities between zero and one.

    Args:
        values: Numeric scores on an unrestricted scale.

    Returns:
        An array with the same shape as ``values`` containing probabilities.

    """
    return 1.0 / (1.0 + np.exp(-values))


def _generate_medications(
    rng: np.random.Generator, diagnoses: np.ndarray
) -> np.ndarray:
    """Choose a plausible medication for each synthetic diagnosis group.

    Args:
        rng: NumPy random-number generator controlling reproducibility.
        diagnoses: Synthetic diagnosis category for every referral.

    Returns:
        An array of medication names aligned with ``diagnoses``.

    """
    medications = np.empty(len(diagnoses), dtype=object)
    for diagnosis, choices in MEDICATIONS_BY_DIAGNOSIS.items():
        mask = diagnoses == diagnosis
        medications[mask] = rng.choice(choices, size=int(mask.sum()))
    return medications


def _generate_auth_status(
    rng: np.random.Generator,
    prior_auth_required: np.ndarray,
    days_since_referral_received: np.ndarray,
    payer_avg_auth_days: np.ndarray,
    payer_prior_auth_denial_rate: np.ndarray,
) -> np.ndarray:
    """Generate internally consistent prior-authorization statuses.

    Referrals that do not require authorization always receive ``not_required``.
    For required authorizations, an older referral is more likely to have moved
    beyond ``not_started`` and toward ``approved`` or ``denied``.

    Args:
        rng: NumPy random-number generator controlling reproducibility.
        prior_auth_required: Whether authorization is required for each referral.
        days_since_referral_received: Days since the clinic received each referral.
        payer_avg_auth_days: Historical payer turnaround time for every referral.
        payer_prior_auth_denial_rate: Historical payer authorization-denial rate
            for every referral.

    Returns:
        An array containing one authorization status per referral.

    """
    status = np.full(len(prior_auth_required), "not_required", dtype=object)
    required_indices = np.flatnonzero(prior_auth_required)
    if not len(required_indices):
        return status

    days = days_since_referral_received[required_indices]
    average_days = payer_avg_auth_days[required_indices]
    denial_rate = payer_prior_auth_denial_rate[required_indices]

    not_started_probability = np.clip(0.31 - (0.025 * days), 0.07, 0.31)
    approved_probability = np.clip(
        0.10 + (0.50 * days / (average_days + days + 1)), 0.10, 0.55
    )
    denied_probability = denial_rate * 0.55
    pending_probability = 1.0 - (
        not_started_probability + approved_probability + denied_probability
    )

    draws = rng.random(len(required_indices))
    not_started_cutoff = not_started_probability
    pending_cutoff = not_started_cutoff + pending_probability
    approved_cutoff = pending_cutoff + approved_probability

    required_statuses = np.select(
        [
            draws < not_started_cutoff,
            draws < pending_cutoff,
            draws < approved_cutoff,
        ],
        ["not_started", "pending", "approved"],
        default="denied",
    )
    status[required_indices] = required_statuses
    return status


def generate_referrals(row_count: int = 10_000, seed: int = 42) -> pd.DataFrame:
    """Generate a reproducible table of synthetic infusion referrals.

    The generated outcome is probabilistic. Operational blockers increase the
    chance of delay, but random noise prevents any blocker from guaranteeing an
    outcome. No real patient or payer information is used.

    Args:
        row_count: Number of referral records to generate. Must be positive.
        seed: Seed for NumPy's random-number generator. Reusing the same seed and
            row count produces the same records.

    Returns:
        A DataFrame with one referral per row and the fields documented in
        ``docs/data_dictionary.md``.

    Raises:
        ValueError: If ``row_count`` is less than one.

    """
    if row_count < 1:
        raise ValueError("row_count must be at least 1")

    rng = np.random.default_rng(seed)

    diagnoses = rng.choice(
        list(MEDICATIONS_BY_DIAGNOSIS),
        size=row_count,
        p=[0.30, 0.18, 0.17, 0.22, 0.13],
    )
    medications = _generate_medications(rng, diagnoses)

    payer_names = list(PAYER_PROFILES)
    payers = rng.choice(
        payer_names,
        size=row_count,
        p=[PAYER_PROFILES[name].selection_weight for name in payer_names],
    )
    payer_avg_auth_days = np.array(
        [PAYER_PROFILES[name].average_auth_days for name in payers]
    )
    payer_prior_auth_denial_rate = np.array(
        [PAYER_PROFILES[name].prior_auth_denial_rate for name in payers]
    )
    payer_extra_document_rate = np.array(
        [PAYER_PROFILES[name].extra_document_rate for name in payers]
    )

    days_since_referral_received = np.clip(
        np.rint(rng.gamma(shape=2.2, scale=3.0, size=row_count)), 0, 30
    ).astype(int)
    referring_office_avg_response_days = np.round(
        np.clip(rng.lognormal(mean=0.65, sigma=0.55, size=row_count), 0.5, 9.0),
        1,
    )

    signature_probability = np.clip(
        0.97 - (0.055 * referring_office_avg_response_days), 0.52, 0.95
    )
    notes_probability = np.clip(
        0.96 - (0.045 * referring_office_avg_response_days), 0.58, 0.94
    )
    labs_probability = np.clip(
        0.93 - (0.050 * referring_office_avg_response_days), 0.52, 0.91
    )
    physician_signature_received = rng.random(row_count) < signature_probability
    clinical_notes_received = rng.random(row_count) < notes_probability
    labs_received = rng.random(row_count) < labs_probability

    prior_auth_required = rng.random(row_count) < np.array(
        [PRIOR_AUTH_PROBABILITY[name] for name in medications]
    )
    prior_auth_status = _generate_auth_status(
        rng,
        prior_auth_required,
        days_since_referral_received,
        payer_avg_auth_days,
        payer_prior_auth_denial_rate,
    )

    scheduling_difficulty = rng.choice(
        ["low", "medium", "high"], size=row_count, p=[0.59, 0.29, 0.12]
    )
    difficulty_missed_call_probability = {
        "low": 0.18,
        "medium": 0.42,
        "high": 0.68,
    }
    patient_contact_attempts = np.clip(
        rng.poisson(0.25 + (0.16 * days_since_referral_received)), 0, 6
    )
    missed_patient_calls = np.array(
        [
            rng.binomial(
                attempts, difficulty_missed_call_probability[difficulty]
            )
            for attempts, difficulty in zip(
                patient_contact_attempts, scheduling_difficulty, strict=True
            )
        ]
    )

    financial_assistance_needed = rng.random(row_count) < 0.17
    clinical_priority = rng.choice(
        ["routine", "elevated", "time_sensitive"],
        size=row_count,
        p=[0.63, 0.27, 0.10],
    )

    auth_status_effect = pd.Series(prior_auth_status).map(
        {
            "not_required": -0.30,
            "not_started": 1.35,
            "pending": 0.65,
            "approved": -0.75,
            "denied": 1.80,
        }
    ).to_numpy()
    scheduling_effect = pd.Series(scheduling_difficulty).map(
        {"low": 0.0, "medium": 0.35, "high": 0.85}
    ).to_numpy()

    # This latent score encodes the assumptions we want a future model to
    # rediscover. Coefficients are simulation choices, not clinical estimates.
    delay_score = (
        -2.75
        + 0.90 * (~physician_signature_received)
        + 0.58 * (~clinical_notes_received)
        + 0.68 * (~labs_received)
        + auth_status_effect
        + 0.085 * days_since_referral_received
        + 0.12 * (payer_avg_auth_days - 4.0)
        + 1.10 * payer_extra_document_rate
        + 1.80 * payer_prior_auth_denial_rate
        + 0.14 * referring_office_avg_response_days
        + 0.28 * missed_patient_calls
        + scheduling_effect
        + 0.32 * financial_assistance_needed
        # Noise prevents the generated outcome from becoming deterministic.
        + rng.normal(0.0, 0.60, size=row_count)
    )
    delay_probability = _sigmoid(delay_score)
    treatment_delayed = rng.random(row_count) < delay_probability
    delay_days = np.where(
        treatment_delayed,
        1
        + rng.poisson(
            1.2
            + (3.8 * delay_probability)
            + (0.12 * np.maximum(days_since_referral_received - 4, 0))
        ),
        0,
    )
    delay_days = np.clip(delay_days, 0, 30)

    return pd.DataFrame(
        {
            "referral_id": [f"REF-{number:06d}" for number in range(1, row_count + 1)],
            "patient_id": [
                f"PAT-{number:06d}"
                for number in rng.integers(1, max(2, row_count * 2), row_count)
            ],
            "age_group": rng.choice(
                ["0-17", "18-34", "35-49", "50-64", "65+"],
                size=row_count,
                p=[0.04, 0.17, 0.23, 0.31, 0.25],
            ),
            "diagnosis_category": diagnoses,
            "medication": medications,
            "payer": payers,
            "prior_auth_required": prior_auth_required,
            "prior_auth_status": prior_auth_status,
            "physician_signature_received": physician_signature_received,
            "clinical_notes_received": clinical_notes_received,
            "labs_received": labs_received,
            "days_since_referral_received": days_since_referral_received,
            "patient_contact_attempts": patient_contact_attempts,
            "missed_patient_calls": missed_patient_calls,
            "referring_office_avg_response_days": referring_office_avg_response_days,
            "payer_avg_auth_days": payer_avg_auth_days,
            "payer_prior_auth_denial_rate": payer_prior_auth_denial_rate,
            "payer_extra_document_rate": payer_extra_document_rate,
            "patient_scheduling_difficulty": scheduling_difficulty,
            "financial_assistance_needed": financial_assistance_needed,
            "clinical_priority": clinical_priority,
            "treatment_delayed": treatment_delayed,
            "delay_days": delay_days,
        }
    )


def write_dataset(
    output_path: Path = DEFAULT_OUTPUT_PATH, row_count: int = 10_000, seed: int = 42
) -> pd.DataFrame:
    """Generate referrals and write them to a CSV file.

    Parent directories are created automatically when they do not already exist.

    Args:
        output_path: Destination of the generated CSV file.
        row_count: Number of referral records to generate.
        seed: Seed used to make the output reproducible.

    Returns:
        The generated DataFrame, matching the contents written to ``output_path``.

    Raises:
        ValueError: If ``row_count`` is less than one.
        OSError: If the destination cannot be created or written.

    """
    referrals = generate_referrals(row_count=row_count, seed=seed)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    referrals.to_csv(output_path, index=False)
    return referrals


def _parse_args() -> argparse.Namespace:
    """Parse command-line options.

    Returns:
        The parsed row count, random seed, and output path.

    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=10_000, help="Number of records")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--output", type=Path, default=DEFAULT_OUTPUT_PATH, help="Output CSV path"
    )
    return parser.parse_args()


def main() -> None:
    """Run the command-line data-generation workflow."""
    args = _parse_args()
    referrals = write_dataset(args.output, args.rows, args.seed)
    delay_rate = referrals["treatment_delayed"].mean()
    print(f"Wrote {len(referrals):,} synthetic referrals to {args.output}")
    print(f"Synthetic delay rate: {delay_rate:.1%}")


if __name__ == "__main__":
    main()
