"""Engineer model-ready features from synthetic infusion referrals.

The functions in this module are deterministic: the same raw referral produces
the same engineered values. Clinical priority is accepted only as a value supplied
by an external qualified workflow; this module never infers medical urgency.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

TARGET_COLUMN = "treatment_delayed"
LEAKAGE_COLUMNS = [TARGET_COLUMN, "delay_days"]
IDENTIFIER_COLUMNS = ["referral_id", "patient_id"]

DOCUMENT_COLUMNS = [
    "physician_signature_received",
    "clinical_notes_received",
    "labs_received",
]

RAW_REQUIRED_COLUMNS = [
    "age_group",
    "diagnosis_category",
    "medication",
    "prior_auth_required",
    "prior_auth_status",
    *DOCUMENT_COLUMNS,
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
]

NUMERIC_FEATURES = [
    "days_since_referral_received",
    "patient_contact_attempts",
    "missed_patient_calls",
    "referring_office_avg_response_days",
    "missing_document_count",
    "days_over_expected_auth_time",
    "payer_friction_score",
    "patient_friction_score",
    "contact_failure_rate",
]

CATEGORICAL_FEATURES = [
    "age_group",
    "diagnosis_category",
    "medication",
    "prior_auth_status",
    "patient_scheduling_difficulty",
    "referral_age_bucket",
]

BINARY_FEATURES = [
    "prior_auth_required",
    *DOCUMENT_COLUMNS,
    "financial_assistance_needed",
    "has_missing_critical_document",
    "authorization_blocked",
]

MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES + BINARY_FEATURES
REFERRAL_AGE_LABELS = ["0-2 days", "3-5 days", "6-10 days", "11+ days"]


def _validate_required_columns(referrals: pd.DataFrame) -> None:
    """Raise an informative error when raw inputs are missing."""
    missing_columns = sorted(set(RAW_REQUIRED_COLUMNS) - set(referrals.columns))
    if missing_columns:
        missing_text = ", ".join(missing_columns)
        raise ValueError(f"Cannot engineer features; missing columns: {missing_text}")


def _validate_operational_counts(referrals: pd.DataFrame) -> None:
    """Reject impossible negative or internally inconsistent workflow counts."""
    nonnegative_columns = [
        "days_since_referral_received",
        "patient_contact_attempts",
        "missed_patient_calls",
        "referring_office_avg_response_days",
        "payer_avg_auth_days",
    ]
    if (referrals[nonnegative_columns] < 0).any().any():
        raise ValueError("Operational counts and day values cannot be negative")
    if (
        referrals["missed_patient_calls"]
        > referrals["patient_contact_attempts"]
    ).any():
        raise ValueError("missed_patient_calls cannot exceed contact attempts")


def _boolean_to_float(values: pd.DataFrame) -> pd.DataFrame:
    """Convert Boolean indicators to the numeric form expected by scikit-learn."""
    return values.astype(float)


def engineer_features(referrals: pd.DataFrame) -> pd.DataFrame:
    """Add deterministic operational-risk features to referral records.

    Args:
        referrals: Raw referral records containing ``RAW_REQUIRED_COLUMNS``.

    Returns:
        A copy of ``referrals`` with eight additional engineered columns.

    Raises:
        ValueError: If required fields are missing or workflow counts are invalid.

    """
    _validate_required_columns(referrals)
    _validate_operational_counts(referrals)
    featured = referrals.copy()

    missing_documents = ~featured[DOCUMENT_COLUMNS].astype(bool)
    featured["missing_document_count"] = missing_documents.sum(axis=1).astype(int)
    # For this prototype, every listed document is treated as operationally
    # critical. Payer-specific requirements will refine this rule later.
    featured["has_missing_critical_document"] = missing_documents.any(axis=1)

    featured["authorization_blocked"] = featured["prior_auth_required"].astype(
        bool
    ) & featured["prior_auth_status"].isin(["not_started", "denied"])

    authorization_is_open = featured["prior_auth_required"].astype(bool) & ~featured[
        "prior_auth_status"
    ].isin(["approved", "not_required"])
    days_over_expected = (
        featured["days_since_referral_received"]
        - featured["payer_avg_auth_days"]
    ).clip(lower=0)
    featured["days_over_expected_auth_time"] = days_over_expected.where(
        authorization_is_open, 0.0
    )

    # Fixed operational reference ranges make the score reproducible for both
    # training records and future single-referral predictions.
    authorization_time_component = (
        featured["payer_avg_auth_days"] / 10.0
    ).clip(0, 1)
    denial_component = (featured["payer_prior_auth_denial_rate"] / 0.25).clip(
        0, 1
    )
    extra_document_component = (featured["payer_extra_document_rate"] / 0.50).clip(
        0, 1
    )
    featured["payer_friction_score"] = 100 * (
        0.45 * authorization_time_component
        + 0.30 * denial_component
        + 0.25 * extra_document_component
    )

    attempts = featured["patient_contact_attempts"].astype(float)
    missed_calls = featured["missed_patient_calls"].astype(float)
    featured["contact_failure_rate"] = np.divide(
        missed_calls,
        attempts,
        out=np.zeros(len(featured), dtype=float),
        where=attempts.to_numpy() > 0,
    )

    scheduling_component = (
        featured["patient_scheduling_difficulty"]
        .map({"low": 0.0, "medium": 0.5, "high": 1.0})
        .fillna(0.5)
    )
    assistance_component = featured["financial_assistance_needed"].astype(float)
    featured["patient_friction_score"] = 100 * (
        0.45 * scheduling_component
        + 0.35 * featured["contact_failure_rate"]
        + 0.20 * assistance_component
    )

    featured["referral_age_bucket"] = pd.cut(
        featured["days_since_referral_received"],
        bins=[-np.inf, 2, 5, 10, np.inf],
        labels=REFERRAL_AGE_LABELS,
        ordered=True,
    )
    return featured


def split_features_and_target(
    referrals: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series]:
    """Create the model input table and binary target without leakage fields.

    Args:
        referrals: Raw labeled referral records.

    Returns:
        A tuple containing model features and the integer binary target.

    Raises:
        ValueError: If the treatment-delay target is missing.

    """
    if TARGET_COLUMN not in referrals.columns:
        raise ValueError(f"Dataset is missing target column: {TARGET_COLUMN}")
    featured = engineer_features(referrals)
    model_inputs = featured[MODEL_FEATURES].copy()
    target = referrals[TARGET_COLUMN].astype(int).copy()
    return model_inputs, target


def build_preprocessor() -> ColumnTransformer:
    """Build an unfitted scikit-learn transformer for model input features.

    Numeric values are median-imputed and standardized. Categories are
    most-frequent-imputed and one-hot encoded. Binary fields are imputed but are
    left on their natural zero/one scale.

    Returns:
        An unfitted transformer that produces a named pandas DataFrame.

    """
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "one_hot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )
    binary_pipeline = Pipeline(
        steps=[
            (
                "boolean_to_float",
                FunctionTransformer(_boolean_to_float, feature_names_out="one-to-one"),
            ),
            ("imputer", SimpleImputer(strategy="most_frequent")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
            ("binary", binary_pipeline, BINARY_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return preprocessor.set_output(transform="pandas")
