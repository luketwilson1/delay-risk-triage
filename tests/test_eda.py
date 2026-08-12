"""Tests for exploratory-analysis helpers."""

import pandas as pd

from src.eda import AGE_BUCKET_ORDER, delay_rate_by, prepare_analysis_data


def test_referral_age_buckets_include_boundaries() -> None:
    """Referral-age boundaries should fall into the documented buckets."""
    referrals = pd.DataFrame(
        {"days_since_referral_received": [0, 2, 3, 5, 6, 10, 11, 30]}
    )

    prepared = prepare_analysis_data(referrals)

    assert prepared["referral_age_bucket"].astype(str).tolist() == [
        "0-2 days",
        "0-2 days",
        "3-5 days",
        "3-5 days",
        "6-10 days",
        "6-10 days",
        "11+ days",
        "11+ days",
    ]


def test_delay_rate_by_respects_requested_order() -> None:
    """Grouped summaries should preserve a meaningful category order."""
    referrals = pd.DataFrame(
        {
            "referral_age_bucket": pd.Categorical(
                ["11+ days", "0-2 days", "3-5 days", "6-10 days"],
                categories=AGE_BUCKET_ORDER,
                ordered=True,
            ),
            "treatment_delayed": [True, False, True, False],
        }
    )

    summary = delay_rate_by(
        referrals, "referral_age_bucket", order=AGE_BUCKET_ORDER
    )

    assert summary["referral_age_bucket"].astype(str).tolist() == AGE_BUCKET_ORDER
