"""Tests for deterministic operational recommendations."""

from src.recommendation import recommend_actions


def test_recommendations_map_from_verified_factor_codes() -> None:
    """Known explanation codes should produce ordered workflow actions."""
    explanation = {
        "top_factors": [
            {"code": "labs_missing"},
            {"code": "authorization_not_started"},
            {"code": "unsuccessful_patient_contact"},
        ]
    }

    actions = recommend_actions(explanation)

    assert [action.code for action in actions] == [
        "start_prior_authorization",
        "request_laboratory_documents",
        "continue_patient_outreach",
    ]


def test_duplicate_action_is_returned_once() -> None:
    """Equivalent payer-friction reasons should not duplicate an action."""
    explanation = {
        "top_factors": [
            {"code": "payer_friction_high"},
            {"code": "payer_friction_elevated"},
        ]
    }

    actions = recommend_actions(explanation)

    assert len(actions) == 1
    assert actions[0].code == "monitor_payer_authorization"


def test_fallback_action_is_available() -> None:
    """Cases without major factors should still receive a safe review action."""
    actions = recommend_actions({"top_factors": []})

    assert len(actions) == 1
    assert actions[0].code == "review_referral"
