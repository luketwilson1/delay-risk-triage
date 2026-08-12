"""Tests for pure dashboard filtering behavior."""

import pandas as pd

from app.dashboard import filter_ranked_referrals


def test_dashboard_filters_preserve_existing_rank_order() -> None:
    """Filtering should not recalculate or reorder global queue ranks."""
    ranked = pd.DataFrame(
        {
            "priority_rank": [1, 2, 3],
            "risk_category": ["HIGH", "MEDIUM", "HIGH"],
            "payer": ["A", "B", "A"],
            "medication": ["M1", "M1", "M2"],
            "prior_auth_status": ["denied", "pending", "approved"],
        }
    )

    filtered = filter_ranked_referrals(
        ranked,
        risk_levels=["HIGH"],
        payers=["A"],
        medications=["M1", "M2"],
        authorization_statuses=["denied", "approved"],
    )

    assert filtered["priority_rank"].tolist() == [1, 3]
