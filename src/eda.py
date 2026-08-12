"""Explore and visualize the synthetic infusion-referral dataset.

This module produces a Markdown summary and a compact chart without modifying the
source CSV. The analysis concerns operational delay only and does not evaluate
medical necessity or infer clinical urgency.

Typical usage:

    python -m src.eda
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402

DEFAULT_INPUT_PATH = Path("data/referrals.csv")
DEFAULT_OUTPUT_DIR = Path("reports")
TARGET_COLUMN = "treatment_delayed"
REQUIRED_COLUMNS = {
    "referral_id",
    "patient_id",
    "payer",
    "medication",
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
    "clinical_priority",
    TARGET_COLUMN,
    "delay_days",
}

AGE_BUCKET_ORDER = ["0-2 days", "3-5 days", "6-10 days", "11+ days"]
AUTH_STATUS_ORDER = [
    "approved",
    "not_required",
    "pending",
    "not_started",
    "denied",
]


def load_referrals(input_path: Path = DEFAULT_INPUT_PATH) -> pd.DataFrame:
    """Load referral data and validate columns required by the analysis.

    Args:
        input_path: Location of the synthetic referral CSV.

    Returns:
        The loaded referral DataFrame.

    Raises:
        FileNotFoundError: If ``input_path`` does not exist.
        ValueError: If one or more required columns are missing.

    """
    referrals = pd.read_csv(input_path)
    missing_columns = sorted(REQUIRED_COLUMNS - set(referrals.columns))
    if missing_columns:
        missing_text = ", ".join(missing_columns)
        raise ValueError(f"Dataset is missing required columns: {missing_text}")
    return referrals


def prepare_analysis_data(referrals: pd.DataFrame) -> pd.DataFrame:
    """Add derived fields used only for analysis and visualization.

    Args:
        referrals: Raw synthetic referral records.

    Returns:
        A copy containing an ordered ``referral_age_bucket`` column.

    """
    prepared = referrals.copy()
    prepared["referral_age_bucket"] = pd.cut(
        prepared["days_since_referral_received"],
        bins=[-float("inf"), 2, 5, 10, float("inf")],
        labels=AGE_BUCKET_ORDER,
        ordered=True,
    )
    return prepared


def delay_rate_by(
    referrals: pd.DataFrame, column: str, order: list[str] | None = None
) -> pd.DataFrame:
    """Calculate referral counts and delay rates for a categorical field.

    Args:
        referrals: Prepared referral records.
        column: Column whose categories define the groups.
        order: Optional category order for the returned table.

    Returns:
        A table containing the grouping field, referral count, and delay rate.

    """
    summary = (
        referrals.groupby(column, observed=True)[TARGET_COLUMN]
        .agg(referrals="size", delay_rate="mean")
        .reset_index()
    )
    if order is not None:
        summary[column] = pd.Categorical(
            summary[column], categories=order, ordered=True
        )
        summary = summary.sort_values(column).reset_index(drop=True)
    return summary


def _format_markdown_table(table: pd.DataFrame) -> str:
    """Render a small DataFrame as a dependency-free Markdown table."""

    def format_value(value: object, column: str) -> str:
        """Format one table value for human-readable Markdown output."""
        if column == "delay_rate" or column == "correlation":
            return f"{float(value):.1%}"
        if column == "referrals":
            return f"{int(value):,}"
        return str(value)

    headers = [str(column) for column in table.columns]
    lines = [
        f"| {' | '.join(headers)} |",
        f"| {' | '.join(['---'] * len(headers))} |",
    ]
    for row in table.itertuples(index=False, name=None):
        formatted = [
            format_value(value, column)
            for value, column in zip(row, table.columns, strict=True)
        ]
        lines.append(f"| {' | '.join(formatted)} |")
    return "\n".join(lines)


def _document_status_table(referrals: pd.DataFrame) -> pd.DataFrame:
    """Calculate delay rates for present and missing document states."""
    rows: list[dict[str, object]] = []
    document_columns = {
        "Physician signature": "physician_signature_received",
        "Clinical notes": "clinical_notes_received",
        "Labs": "labs_received",
    }
    for label, column in document_columns.items():
        rates = referrals.groupby(column)[TARGET_COLUMN].agg(
            referrals="size", delay_rate="mean"
        )
        for received, status in [(True, "Present"), (False, "Missing")]:
            rows.append(
                {
                    "document": label,
                    "status": status,
                    "referrals": int(rates.loc[received, "referrals"]),
                    "delay_rate": float(rates.loc[received, "delay_rate"]),
                }
            )
    return pd.DataFrame(rows)


def _numeric_correlation_table(referrals: pd.DataFrame) -> pd.DataFrame:
    """Measure linear associations without including post-outcome leakage."""
    candidate_columns = [
        "days_since_referral_received",
        "patient_contact_attempts",
        "missed_patient_calls",
        "referring_office_avg_response_days",
        "payer_avg_auth_days",
        "payer_prior_auth_denial_rate",
        "payer_extra_document_rate",
    ]
    correlations = (
        referrals[candidate_columns + [TARGET_COLUMN]]
        .corr(numeric_only=True)[TARGET_COLUMN]
        .drop(TARGET_COLUMN)
        .sort_values(ascending=False)
        .rename("correlation")
        .rename_axis("field")
        .reset_index(name="correlation")
    )
    return correlations


def _style_axis(axis: Axes, title: str) -> None:
    """Apply consistent, restrained styling to one percentage chart."""
    axis.set_title(title, loc="left", fontsize=12, fontweight="bold")
    axis.set_ylabel("Delay rate")
    axis.yaxis.set_major_formatter(PercentFormatter(1.0))
    axis.set_ylim(0, 0.82)
    axis.grid(axis="y", color="#D1D5DB", linewidth=0.7, alpha=0.7)
    axis.set_axisbelow(True)
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.tick_params(axis="x", labelrotation=18)


def _add_rate_labels(axis: Axes) -> None:
    """Add exact percentage labels above bars in one chart."""
    for bar in axis.patches:
        height = bar.get_height()
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            height + 0.018,
            f"{height:.0%}",
            ha="center",
            va="bottom",
            fontsize=9,
        )


def create_overview_chart(referrals: pd.DataFrame, output_path: Path) -> None:
    """Create a four-panel overview of the primary operational delay patterns.

    Args:
        referrals: Prepared synthetic referral records.
        output_path: Destination PNG path.

    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(2, 2, figsize=(15, 10), constrained_layout=True)
    figure.suptitle(
        "Synthetic infusion referral delay patterns\n"
        "Operational workflow outcomes only — not clinical prioritization",
        fontsize=16,
        fontweight="bold",
    )

    payer = delay_rate_by(referrals, "payer").sort_values("delay_rate")
    axes[0, 0].bar(payer["payer"], payer["delay_rate"], color="#2563EB")
    _style_axis(axes[0, 0], "Fictional payer profiles create different friction")
    _add_rate_labels(axes[0, 0])

    authorization = delay_rate_by(
        referrals, "prior_auth_status", AUTH_STATUS_ORDER
    )
    auth_colors = ["#16A34A", "#6B7280", "#F59E0B", "#F97316", "#DC2626"]
    axes[0, 1].bar(
        authorization["prior_auth_status"].astype(str),
        authorization["delay_rate"],
        color=auth_colors,
    )
    _style_axis(axes[0, 1], "Authorization status is the strongest visible signal")
    _add_rate_labels(axes[0, 1])

    documents = _document_status_table(referrals)
    document_pivot = documents.pivot(
        index="document", columns="status", values="delay_rate"
    ).reindex(["Physician signature", "Clinical notes", "Labs"])
    document_pivot[["Present", "Missing"]].plot.bar(
        ax=axes[1, 0], color=["#16A34A", "#DC2626"], width=0.72
    )
    _style_axis(axes[1, 0], "Missing documentation increases delay")
    axes[1, 0].set_xlabel("")
    axes[1, 0].legend(frameon=False, ncols=2)
    _add_rate_labels(axes[1, 0])

    referral_age = delay_rate_by(
        referrals, "referral_age_bucket", AGE_BUCKET_ORDER
    )
    axes[1, 1].bar(
        referral_age["referral_age_bucket"].astype(str),
        referral_age["delay_rate"],
        color="#7C3AED",
    )
    _style_axis(axes[1, 1], "Older referrals are more likely to be delayed")
    _add_rate_labels(axes[1, 1])

    figure.savefig(output_path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def build_markdown_summary(referrals: pd.DataFrame) -> str:
    """Build an auditable Markdown report from the prepared dataset.

    Args:
        referrals: Prepared synthetic referral records.

    Returns:
        Complete Markdown analysis report.

    """
    delay_count = int(referrals[TARGET_COLUMN].sum())
    patient_counts = referrals["patient_id"].value_counts()
    repeated_patient_count = int((patient_counts > 1).sum())

    payer = delay_rate_by(referrals, "payer").sort_values(
        "delay_rate", ascending=False
    )
    medication = delay_rate_by(referrals, "medication").sort_values(
        "delay_rate", ascending=False
    )
    authorization = delay_rate_by(
        referrals, "prior_auth_status", AUTH_STATUS_ORDER
    )
    referral_age = delay_rate_by(
        referrals, "referral_age_bucket", AGE_BUCKET_ORDER
    )
    scheduling = delay_rate_by(
        referrals,
        "patient_scheduling_difficulty",
        ["low", "medium", "high"],
    )
    clinical_priority = delay_rate_by(
        referrals,
        "clinical_priority",
        ["routine", "elevated", "time_sensitive"],
    )
    documents = _document_status_table(referrals)
    correlations = _numeric_correlation_table(referrals)

    missing_signature = documents.query(
        "document == 'Physician signature' and status == 'Missing'"
    )["delay_rate"].iloc[0]
    present_signature = documents.query(
        "document == 'Physician signature' and status == 'Present'"
    )["delay_rate"].iloc[0]
    priority_spread = (
        clinical_priority["delay_rate"].max()
        - clinical_priority["delay_rate"].min()
    )
    payer_profile_columns = [
        "payer_avg_auth_days",
        "payer_prior_auth_denial_rate",
        "payer_extra_document_rate",
    ]
    payer_profile_correlations = referrals[payer_profile_columns].corr().abs()
    payer_pair_correlations = [
        payer_profile_correlations.iloc[row, column]
        for row in range(len(payer_profile_columns))
        for column in range(row + 1, len(payer_profile_columns))
    ]

    sections = [
        "# Exploratory data analysis",
        "",
        "> This report analyzes entirely synthetic operational data. It does not "
        "evaluate medical necessity or infer clinical urgency.",
        "",
        "## Data quality",
        "",
        f"- Rows: **{len(referrals):,}**",
        f"- Columns: **{len(referrals.columns) - 1} raw + 1 analysis-only bucket**",
        f"- Missing values: **{int(referrals.isna().sum().sum())}**",
        f"- Unique referral IDs: **{referrals['referral_id'].nunique():,}**",
        f"- Unique patient IDs: **{referrals['patient_id'].nunique():,}**",
        f"- Patients with multiple referrals: **{repeated_patient_count:,}**",
        "",
        "Repeated patients create a possible train/test leakage path. A later "
        "model split should keep all referrals for one patient in the same split.",
        "",
        "## Class balance",
        "",
        f"- Delayed: **{delay_count:,} ({delay_count / len(referrals):.1%})**",
        f"- Not delayed: **{len(referrals) - delay_count:,} "
        f"({1 - delay_count / len(referrals):.1%})**",
        "",
        "The target is reasonably balanced for an educational baseline. Accuracy "
        "still cannot be used alone because false negatives are operationally costly.",
        "",
        "## Delay rate by payer",
        "",
        _format_markdown_table(payer),
        "",
        "These are fictional payer profiles. Their differences were deliberately "
        "generated and are not claims about real insurers.",
        "",
        "## Delay rate by medication",
        "",
        _format_markdown_table(medication),
        "",
        "Medication effects may partly reflect different prior-authorization "
        "requirements rather than a direct medication effect.",
        "",
        "## Delay rate by prior-authorization status",
        "",
        _format_markdown_table(authorization),
        "",
        "## Delay rate by document status",
        "",
        _format_markdown_table(documents),
        "",
        "## Delay rate by referral age",
        "",
        _format_markdown_table(referral_age),
        "",
        "## Delay rate by scheduling difficulty",
        "",
        _format_markdown_table(scheduling),
        "",
        "## Delay rate by clinician-provided priority",
        "",
        _format_markdown_table(clinical_priority),
        "",
        "Clinical priority was not used to generate delay outcomes. Its observed "
        f"delay-rate spread is only **{priority_spread:.1%}**, consistent with random "
        "variation. It will influence later operational ranking, not define the "
        "prediction target.",
        "",
        "## Numeric correlations with delay",
        "",
        _format_markdown_table(correlations),
        "",
        "Correlation measures linear association, not causation. The post-outcome "
        "field `delay_days` is intentionally excluded because it would leak the "
        "answer.",
        "",
        "## Main findings",
        "",
        "1. Overall synthetic delay prevalence is "
        f"**{delay_count / len(referrals):.1%}**.",
        "2. Authorization denial reaches "
        f"**{authorization.iloc[-1]['delay_rate']:.1%}** "
        f"versus **{authorization.iloc[0]['delay_rate']:.1%}** after approval.",
        f"3. Missing physician signatures show **{missing_signature:.1%}** delay "
        f"versus **{present_signature:.1%}** when present.",
        f"4. The highest-friction fictional payer is **{payer.iloc[0]['payer']}** at "
        f"**{payer.iloc[0]['delay_rate']:.1%}**.",
        "5. Referral age, missed calls, and scheduling difficulty all show the "
        "designed positive relationship with operational delay.",
        "",
        "## Modeling cautions",
        "",
        "- Exclude `treatment_delayed` and `delay_days` from model inputs.",
        "- Split by `patient_id` so the same patient cannot appear in training "
        "and test data.",
        "- Treat payer and medication patterns as synthetic assumptions, not "
        "external facts.",
        "- The payer-history features have pairwise correlations from "
        f"**{min(payer_pair_correlations):.1%}** to "
        f"**{max(payer_pair_correlations):.1%}** because each payer has one fixed "
        "profile. They are redundant rather than independent signals.",
        "- Evaluate recall and false negatives in addition to accuracy.",
        "- Use `clinical_priority` only as clinician-provided context for later "
        "ranking.",
        "",
    ]
    return "\n".join(sections)


def write_analysis(
    referrals: pd.DataFrame, output_dir: Path = DEFAULT_OUTPUT_DIR
) -> tuple[Path, Path]:
    """Write the Markdown summary and overview chart.

    Args:
        referrals: Prepared synthetic referral records.
        output_dir: Directory in which report artifacts are created.

    Returns:
        A tuple containing the Markdown report path and chart path.

    """
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "eda_summary.md"
    chart_path = output_dir / "figures" / "eda_overview.png"
    summary_path.write_text(build_markdown_summary(referrals), encoding="utf-8")
    create_overview_chart(referrals, chart_path)
    return summary_path, chart_path


def _parse_args() -> argparse.Namespace:
    """Parse command-line options for the EDA workflow.

    Returns:
        The parsed input and output paths.

    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def main() -> None:
    """Run the complete exploratory-analysis workflow."""
    args = _parse_args()
    referrals = prepare_analysis_data(load_referrals(args.input))
    summary_path, chart_path = write_analysis(referrals, args.output_dir)
    print(f"Analyzed {len(referrals):,} synthetic referrals")
    print(f"Summary: {summary_path}")
    print(f"Chart: {chart_path}")


if __name__ == "__main__":
    main()
