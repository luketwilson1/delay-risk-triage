"""Interactive Streamlit dashboard for synthetic referral triage."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from src.explain import explain_referral
from src.predict import load_scoring_assets, score_and_rank_referrals
from src.recommendation import recommend_actions

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "referrals.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "delay_model.pkl"
METRICS_PATH = PROJECT_ROOT / "reports" / "model_metrics.json"


@st.cache_resource(show_spinner="Loading model and ranking referrals...")
def load_application_data() -> tuple[pd.DataFrame, pd.DataFrame, Any, Any]:
    """Load immutable prototype assets once per Streamlit server process."""
    referrals = pd.read_csv(DATA_PATH)
    model, config = load_scoring_assets(MODEL_PATH, METRICS_PATH)
    ranked = score_and_rank_referrals(referrals, model, config)
    return referrals, ranked, model, config


def filter_ranked_referrals(
    ranked: pd.DataFrame,
    risk_levels: list[str],
    payers: list[str],
    medications: list[str],
    authorization_statuses: list[str],
) -> pd.DataFrame:
    """Apply dashboard filters without changing original queue ranks.

    Args:
        ranked: Complete ranked referral work queue.
        risk_levels: Included operational risk categories.
        payers: Included fictional payer names.
        medications: Included medication names.
        authorization_statuses: Included authorization states.

    Returns:
        Filtered work queue preserving its original priority order.

    """
    mask = (
        ranked["risk_category"].isin(risk_levels)
        & ranked["payer"].isin(payers)
        & ranked["medication"].isin(medications)
        & ranked["prior_auth_status"].isin(authorization_statuses)
    )
    return ranked.loc[mask].copy()


def _format_document_list(missing_documents: list[str]) -> str:
    """Format missing documents for the work-queue table."""
    return ", ".join(missing_documents) if missing_documents else "None"


def _configure_page() -> None:
    """Set dashboard metadata and restrained visual styling."""
    st.set_page_config(
        page_title="Infusion Delay Risk Triage",
        page_icon="⏱️",
        layout="wide",
    )
    st.markdown(
        """
        <style>
        .block-container {padding-top: 1.8rem; padding-bottom: 3rem;}
        [data-testid="stMetric"] {
            background: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-radius: 0.65rem;
            padding: 0.85rem;
        }
        [data-testid="stMetric"] * {color: #0F172A !important;}
        .safety-note {
            background: #EFF6FF;
            border-left: 4px solid #2563EB;
            border-radius: 0.35rem;
            color: #172554;
            padding: 0.75rem 1rem;
            margin-bottom: 1rem;
        }
        .safety-note strong {color: #172554;}
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_sidebar_filters(ranked: pd.DataFrame) -> tuple[list[str], ...]:
    """Render queue filters and return selected values."""
    st.sidebar.header("Work queue filters")
    risk_order = ["HIGH", "MEDIUM", "LOW"]
    risk_levels = st.sidebar.multiselect(
        "Risk category",
        risk_order,
        default=risk_order,
    )
    payer_options = sorted(ranked["payer"].unique())
    payers = st.sidebar.multiselect("Payer", payer_options, default=payer_options)
    medication_options = sorted(ranked["medication"].unique())
    medications = st.sidebar.multiselect(
        "Medication", medication_options, default=medication_options
    )
    authorization_options = sorted(ranked["prior_auth_status"].unique())
    authorization_statuses = st.sidebar.multiselect(
        "Prior authorization status",
        authorization_options,
        default=authorization_options,
    )
    st.sidebar.divider()
    st.sidebar.caption(
        "All records, payers, and outcomes are synthetic. Clinical priority is "
        "assumed to come from a qualified clinical workflow."
    )
    return risk_levels, payers, medications, authorization_statuses


def _render_queue(filtered: pd.DataFrame) -> None:
    """Render the filtered ranked-referral table."""
    queue = filtered[
        [
            "priority_rank",
            "referral_id",
            "risk_category",
            "delay_probability",
            "priority_score",
            "clinical_priority",
            "payer",
            "medication",
            "prior_auth_status",
            "missing_document_count",
        ]
    ].rename(
        columns={
            "priority_rank": "Rank",
            "referral_id": "Referral",
            "risk_category": "Risk",
            "delay_probability": "Delay probability",
            "priority_score": "Priority score",
            "clinical_priority": "Clinical priority",
            "payer": "Payer",
            "medication": "Medication",
            "prior_auth_status": "Authorization",
            "missing_document_count": "Missing items",
        }
    )
    st.dataframe(
        queue,
        hide_index=True,
        width="stretch",
        height=390,
        column_config={
            "Delay probability": st.column_config.ProgressColumn(
                format="percent", min_value=0.0, max_value=1.0
            ),
            "Priority score": st.column_config.NumberColumn(format="%.1f"),
            "Rank": st.column_config.NumberColumn(format="%d"),
        },
    )


def _render_referral_detail(
    referral_id: str,
    referrals: pd.DataFrame,
    ranked: pd.DataFrame,
    model: Any,
    config: Any,
) -> None:
    """Render explanation, evidence, score components, and recommended actions."""
    ranked_row = ranked.loc[ranked["referral_id"] == referral_id].iloc[0]
    raw_row = referrals.loc[referrals["referral_id"] == referral_id].iloc[0]
    explanation = explain_referral(
        raw_row,
        model,
        config,
        priority_rank=int(ranked_row["priority_rank"]),
        priority_score=float(ranked_row["priority_score"]),
    )
    actions = recommend_actions(explanation)

    st.subheader(f"Referral {referral_id}")
    metric_columns = st.columns(4)
    metric_columns[0].metric(
        "Delay risk", f"{float(ranked_row['delay_probability']):.1%}"
    )
    metric_columns[1].metric("Risk category", ranked_row["risk_category"])
    metric_columns[2].metric(
        "Priority score", f"{float(ranked_row['priority_score']):.1f}"
    )
    metric_columns[3].metric("Queue rank", f"#{int(ranked_row['priority_rank'])}")

    left, right = st.columns([1.35, 1])
    with left:
        st.markdown("#### Why this referral was flagged")
        if explanation["top_factors"]:
            for factor in explanation["top_factors"]:
                change = factor["estimated_probability_change"]
                sensitivity = (
                    f" · model sensitivity {change:+.1%}"
                    if change is not None
                    else ""
                )
                factor_text = (
                    f"- {factor['reason']}  \n"
                    f"  `{factor['evidence']}`{sensitivity}"
                )
                st.markdown(factor_text)
        else:
            st.info(explanation["summary"])

        st.markdown("#### Recommended operational actions")
        for index, action in enumerate(actions, start=1):
            st.markdown(f"{index}. {action.action}")

    with right:
        st.markdown("#### Referral context")
        missing = explanation["missing_documents"]
        st.write(f"**Missing documents:** {_format_document_list(missing)}")
        st.write(f"**Payer:** {raw_row['payer']}")
        st.write(f"**Medication:** {raw_row['medication']}")
        st.write(f"**Authorization:** {raw_row['prior_auth_status']}")
        st.write(f"**Clinical priority:** {raw_row['clinical_priority']}")
        st.write(
            "**Days since clinic receipt:** "
            f"{int(raw_row['days_since_referral_received'])}"
        )

        st.markdown("#### Priority score components")
        component_table = pd.DataFrame(
            {
                "Component": ["Delay risk", "Clinical priority", "Referral age"],
                "Points": [
                    ranked_row["delay_risk_component"],
                    ranked_row["urgency_component"],
                    ranked_row["referral_age_component"],
                ],
            }
        )
        st.dataframe(component_table, hide_index=True, width="stretch")

    st.caption(explanation["sensitivity_note"])


def main() -> None:
    """Render the complete referral-triage dashboard."""
    _configure_page()
    st.title("Infusion Treatment Delay Risk Triage")
    st.markdown(
        '<div class="safety-note"><strong>Operational decision support only.</strong> '
        "This synthetic prototype predicts workflow delay risk. It does not "
        "diagnose patients, determine medical necessity, or assign clinical "
        "urgency.</div>",
        unsafe_allow_html=True,
    )

    try:
        referrals, ranked, model, config = load_application_data()
    except FileNotFoundError as error:
        st.error(f"Required project artifact is missing: {error}")
        st.stop()

    filters = _render_sidebar_filters(ranked)
    filtered = filter_ranked_referrals(ranked, *filters)

    summary_columns = st.columns(4)
    summary_columns[0].metric("Visible referrals", f"{len(filtered):,}")
    summary_columns[1].metric(
        "High risk", f"{int((filtered['risk_category'] == 'HIGH').sum()):,}"
    )
    median_probability = (
        float(filtered["delay_probability"].median()) if len(filtered) else 0.0
    )
    summary_columns[2].metric("Median delay risk", f"{median_probability:.1%}")
    summary_columns[3].metric(
        "Attention threshold", f"{config.high_risk_threshold:.1%}"
    )

    st.subheader("Active referral work queue")
    if filtered.empty:
        st.warning("No referrals match the selected filters.")
        return
    _render_queue(filtered)

    rank_by_referral = filtered.set_index("referral_id")["priority_rank"].to_dict()
    selected_id = st.selectbox(
        "Select a referral for details",
        filtered["referral_id"].tolist(),
        format_func=lambda value: (
            f"#{int(rank_by_referral[value])} — {value}"
        ),
    )
    _render_referral_detail(selected_id, referrals, ranked, model, config)


if __name__ == "__main__":
    main()
