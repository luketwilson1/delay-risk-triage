"""Train and evaluate operational delay-risk classifiers.

This module compares an interpretable logistic-regression baseline with a random
forest. Patient-grouped splits prevent referrals for the same synthetic patient
from appearing in more than one partition.

Typical usage:

    python -m src.train
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.base import ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from src.features import LEAKAGE_COLUMNS, TARGET_COLUMN, build_preprocessor
from src.features import engineer_features as _engineer_features

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402

DEFAULT_DATA_PATH = Path("data/referrals.csv")
DEFAULT_MODEL_PATH = Path("models/delay_model.pkl")
DEFAULT_METRICS_PATH = Path("reports/model_metrics.json")
DEFAULT_REPORT_PATH = Path("reports/model_evaluation.md")
DEFAULT_CHART_PATH = Path("reports/figures/model_evaluation.png")
DEFAULT_THRESHOLD = 0.50
TARGET_VALIDATION_RECALL = 0.80
RANDOM_STATE = 42


@dataclass(frozen=True)
class DatasetSplits:
    """Hold mutually exclusive patient-grouped dataset partitions.

    Attributes:
        train: Records used to fit candidate models.
        validation: Records used to select the candidate model.
        test: Untouched records used for final evaluation after selection.

    """

    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame


def split_by_patient(
    referrals: pd.DataFrame, random_state: int = RANDOM_STATE
) -> DatasetSplits:
    """Create approximately 60/20/20 stratified patient-grouped splits.

    Args:
        referrals: Labeled referrals containing patient IDs and the target.
        random_state: Seed controlling reproducible split assignment.

    Returns:
        Train, validation, and test partitions with disjoint patient groups.

    Raises:
        ValueError: If required split columns are missing.

    """
    required = {"patient_id", TARGET_COLUMN}
    missing = sorted(required - set(referrals.columns))
    if missing:
        raise ValueError(f"Cannot split dataset; missing columns: {', '.join(missing)}")

    outer_splitter = StratifiedGroupKFold(
        n_splits=5, shuffle=True, random_state=random_state
    )
    train_validation_indices, test_indices = next(
        outer_splitter.split(
            referrals,
            referrals[TARGET_COLUMN],
            groups=referrals["patient_id"],
        )
    )
    train_validation = referrals.iloc[train_validation_indices]
    test = referrals.iloc[test_indices]

    inner_splitter = StratifiedGroupKFold(
        n_splits=4, shuffle=True, random_state=random_state + 1
    )
    train_indices, validation_indices = next(
        inner_splitter.split(
            train_validation,
            train_validation[TARGET_COLUMN],
            groups=train_validation["patient_id"],
        )
    )
    train = train_validation.iloc[train_indices]
    validation = train_validation.iloc[validation_indices]

    return DatasetSplits(
        train=train.reset_index(drop=True),
        validation=validation.reset_index(drop=True),
        test=test.reset_index(drop=True),
    )


def _split_xy(referrals: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Separate raw model inputs from the binary outcome."""
    inputs = referrals.drop(columns=LEAKAGE_COLUMNS)
    target = referrals[TARGET_COLUMN].astype(int)
    return inputs, target


def build_model_pipeline(classifier: ClassifierMixin) -> Pipeline:
    """Build a complete raw-referral-to-probability model pipeline.

    Args:
        classifier: Unfitted scikit-learn binary classifier.

    Returns:
        An unfitted pipeline containing feature engineering, preprocessing, and
        classification.

    """
    return Pipeline(
        steps=[
            (
                "feature_engineering",
                FunctionTransformer(_engineer_features, validate=False),
            ),
            ("preprocessor", build_preprocessor()),
            ("classifier", classifier),
        ]
    )


def build_candidates(random_state: int = RANDOM_STATE) -> dict[str, Pipeline]:
    """Construct the two unfitted candidate model pipelines.

    Args:
        random_state: Seed used by stochastic estimators.

    Returns:
        Candidate names mapped to complete unfitted pipelines.

    """
    return {
        "logistic_regression": build_model_pipeline(
            LogisticRegression(max_iter=2_000, random_state=random_state)
        ),
        "random_forest": build_model_pipeline(
            RandomForestClassifier(
                n_estimators=300,
                min_samples_leaf=5,
                class_weight="balanced",
                n_jobs=-1,
                random_state=random_state,
            )
        ),
    }


def evaluate_classifier(
    model: Pipeline,
    inputs: pd.DataFrame,
    target: pd.Series,
    threshold: float = DEFAULT_THRESHOLD,
) -> dict[str, Any]:
    """Evaluate one fitted classifier at a fixed probability threshold.

    Args:
        model: Fitted pipeline supporting ``predict_proba``.
        inputs: Raw referral fields.
        target: Known binary outcomes.
        threshold: Probability at or above which a referral is flagged delayed.

    Returns:
        JSON-serializable metrics and confusion-matrix counts.

    """
    probabilities = model.predict_proba(inputs)[:, 1]
    return _evaluate_probabilities(probabilities, target, threshold)


def _evaluate_probabilities(
    probabilities: np.ndarray,
    target: pd.Series,
    threshold: float,
) -> dict[str, Any]:
    """Calculate classification metrics from cached probabilities."""
    predictions = (probabilities >= threshold).astype(int)
    true_negative, false_positive, false_negative, true_positive = confusion_matrix(
        target, predictions, labels=[0, 1]
    ).ravel()
    false_negative_rate = false_negative / max(false_negative + true_positive, 1)

    return {
        "accuracy": float(accuracy_score(target, predictions)),
        "precision": float(precision_score(target, predictions, zero_division=0)),
        "recall": float(recall_score(target, predictions, zero_division=0)),
        "f1": float(f1_score(target, predictions, zero_division=0)),
        "f2": float(fbeta_score(target, predictions, beta=2, zero_division=0)),
        "roc_auc": float(roc_auc_score(target, probabilities)),
        "false_negative_rate": float(false_negative_rate),
        "confusion_matrix": {
            "true_negative": int(true_negative),
            "false_positive": int(false_positive),
            "false_negative": int(false_negative),
            "true_positive": int(true_positive),
        },
    }


def _select_best_model(validation_metrics: dict[str, dict[str, Any]]) -> str:
    """Select the model with the highest recall-weighted F2, then ROC-AUC."""
    return max(
        validation_metrics,
        key=lambda name: (
            validation_metrics[name]["f2"],
            validation_metrics[name]["roc_auc"],
        ),
    )


def select_attention_threshold(
    model: Pipeline,
    inputs: pd.DataFrame,
    target: pd.Series,
    target_recall: float = TARGET_VALIDATION_RECALL,
) -> tuple[float, dict[str, Any]]:
    """Choose the most precise validation threshold meeting a recall target.

    Args:
        model: Selected candidate fitted on training data only.
        inputs: Raw validation referral fields.
        target: Known validation outcomes.
        target_recall: Minimum desired validation recall.

    Returns:
        The selected threshold and its validation metrics.

    """
    probabilities = model.predict_proba(inputs)[:, 1]
    candidates: list[tuple[float, dict[str, Any]]] = []
    for threshold in np.linspace(0.0, 1.0, 201):
        metrics = _evaluate_probabilities(probabilities, target, float(threshold))
        if metrics["recall"] >= target_recall:
            candidates.append((float(threshold), metrics))

    # Threshold zero always predicts the positive class, so a candidate exists
    # whenever the validation set contains at least one positive observation.
    threshold, metrics = max(
        candidates,
        key=lambda item: (item[1]["precision"], item[1]["f2"], item[0]),
    )
    return round(threshold, 3), metrics


def train_and_evaluate(
    splits: DatasetSplits,
) -> tuple[str, Pipeline, dict[str, Any]]:
    """Fit candidates, select on validation data, and evaluate on test data.

    Args:
        splits: Patient-grouped train, validation, and test records.

    Returns:
        Selected model name, refitted pipeline, and evaluation metadata.

    """
    train_inputs, train_target = _split_xy(splits.train)
    validation_inputs, validation_target = _split_xy(splits.validation)

    validation_metrics: dict[str, dict[str, Any]] = {}
    fitted_candidates: dict[str, Pipeline] = {}
    for name, candidate in build_candidates().items():
        candidate.fit(train_inputs, train_target)
        fitted_candidates[name] = candidate
        validation_metrics[name] = evaluate_classifier(
            candidate, validation_inputs, validation_target
        )

    selected_name = _select_best_model(validation_metrics)
    decision_threshold, tuned_validation_metrics = select_attention_threshold(
        fitted_candidates[selected_name], validation_inputs, validation_target
    )
    combined = pd.concat([splits.train, splits.validation], ignore_index=True)
    combined_inputs, combined_target = _split_xy(combined)
    selected_model = build_candidates()[selected_name]
    selected_model.fit(combined_inputs, combined_target)

    test_inputs, test_target = _split_xy(splits.test)
    test_metrics = evaluate_classifier(
        selected_model, test_inputs, test_target, decision_threshold
    )

    metadata = {
        "selected_model": selected_name,
        "selection_metric": "f2",
        "decision_threshold": decision_threshold,
        "target_validation_recall": TARGET_VALIDATION_RECALL,
        "split": {
            "train_rows": len(splits.train),
            "validation_rows": len(splits.validation),
            "test_rows": len(splits.test),
            "train_delay_rate": float(splits.train[TARGET_COLUMN].mean()),
            "validation_delay_rate": float(
                splits.validation[TARGET_COLUMN].mean()
            ),
            "test_delay_rate": float(splits.test[TARGET_COLUMN].mean()),
        },
        "validation_metrics": validation_metrics,
        "tuned_validation_metrics": tuned_validation_metrics,
        "test_metrics": test_metrics,
    }
    return selected_name, selected_model, metadata


def _format_percent(value: float) -> str:
    """Format one decimal proportion as a percentage string."""
    return f"{value:.1%}"


def build_evaluation_report(metadata: dict[str, Any]) -> str:
    """Create a human-readable Markdown model evaluation report.

    Args:
        metadata: Output metadata from ``train_and_evaluate``.

    Returns:
        Complete Markdown evaluation report.

    """
    validation = metadata["validation_metrics"]
    tuned_validation = metadata["tuned_validation_metrics"]
    test = metadata["test_metrics"]
    split = metadata["split"]
    matrix = test["confusion_matrix"]

    rows = []
    for name, metrics in validation.items():
        rows.append(
            "| "
            + " | ".join(
                [
                    name,
                    _format_percent(metrics["accuracy"]),
                    _format_percent(metrics["precision"]),
                    _format_percent(metrics["recall"]),
                    _format_percent(metrics["f1"]),
                    _format_percent(metrics["f2"]),
                    f"{metrics['roc_auc']:.3f}",
                ]
            )
            + " |"
        )

    return "\n".join(
        [
            "# Delay model evaluation",
            "",
            "> This model predicts synthetic operational delay risk. It does not "
            "diagnose patients, determine medical necessity, or infer urgency.",
            "",
            "## Patient-grouped split",
            "",
            f"- Training: **{split['train_rows']:,}** referrals "
            f"({_format_percent(split['train_delay_rate'])} delayed)",
            f"- Validation: **{split['validation_rows']:,}** referrals "
            f"({_format_percent(split['validation_delay_rate'])} delayed)",
            f"- Test: **{split['test_rows']:,}** referrals "
            f"({_format_percent(split['test_delay_rate'])} delayed)",
            "- Patient overlap between partitions: **0**",
            "",
            "## Validation comparison",
            "",
            "| Model | Accuracy | Precision | Recall | F1 | F2 | ROC-AUC |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            *rows,
            "",
            "F2 weights recall more heavily than precision. It is used for model "
            "selection because missed high-risk referrals are especially costly.",
            "",
            f"Selected model: **{metadata['selected_model']}**",
            "",
            "## Attention-threshold tuning",
            "",
            "The selected model's threshold was tuned using validation data only. "
            f"The chosen threshold is **{metadata['decision_threshold']:.3f}**, "
            "targeting at least "
            f"**{metadata['target_validation_recall']:.0%}** recall.",
            "",
            f"- Tuned validation precision: "
            f"**{_format_percent(tuned_validation['precision'])}**",
            f"- Tuned validation recall: "
            f"**{_format_percent(tuned_validation['recall'])}**",
            f"- Tuned validation F2: **{_format_percent(tuned_validation['f2'])}**",
            "",
            "## Final test metrics",
            "",
            f"- Accuracy: **{_format_percent(test['accuracy'])}**",
            f"- Precision: **{_format_percent(test['precision'])}**",
            f"- Recall: **{_format_percent(test['recall'])}**",
            f"- F1: **{_format_percent(test['f1'])}**",
            f"- F2: **{_format_percent(test['f2'])}**",
            f"- ROC-AUC: **{test['roc_auc']:.3f}**",
            f"- False-negative rate: "
            f"**{_format_percent(test['false_negative_rate'])}**",
            "",
            "## Final test confusion matrix",
            "",
            "| | Predicted not delayed | Predicted delayed |",
            "| --- | ---: | ---: |",
            f"| Actually not delayed | {matrix['true_negative']:,} | "
            f"{matrix['false_positive']:,} |",
            f"| Actually delayed | {matrix['false_negative']:,} | "
            f"{matrix['true_positive']:,} |",
            "",
            "The threshold was selected before this final test evaluation. The test "
            "results were not used to tune it.",
            "",
        ]
    )


def create_evaluation_chart(metadata: dict[str, Any], output_path: Path) -> None:
    """Visualize validation metrics and the final test confusion matrix.

    Args:
        metadata: Output metadata from ``train_and_evaluate``.
        output_path: Destination PNG path.

    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    validation = metadata["validation_metrics"]
    model_names = list(validation)
    metric_names = ["precision", "recall", "f1", "f2", "roc_auc"]
    labels = ["Precision", "Recall", "F1", "F2", "ROC-AUC"]

    figure, axes = plt.subplots(1, 2, figsize=(13, 5.5), constrained_layout=True)
    y_positions = np.arange(len(metric_names))
    colors = ["#2563EB", "#7C3AED"]
    for index, name in enumerate(model_names):
        values = [validation[name][metric] for metric in metric_names]
        positions = y_positions + (index - 0.5) * 0.18
        axes[0].scatter(
            values,
            positions,
            label=name.replace("_", " ").title(),
            color=colors[index],
            s=85,
            zorder=3,
        )
        for value, position in zip(values, positions, strict=True):
            axes[0].text(
                value + 0.008,
                position,
                f"{value:.0%}",
                va="center",
                fontsize=9,
                color=colors[index],
            )
    axes[0].set_title("Validation model comparison", loc="left", fontweight="bold")
    axes[0].set_yticks(y_positions, labels)
    axes[0].set_xlim(0.55, 0.82)
    axes[0].xaxis.set_major_formatter(PercentFormatter(1.0))
    axes[0].grid(axis="x", color="#D1D5DB", alpha=0.7)
    axes[0].set_axisbelow(True)
    axes[0].legend(frameon=False)
    axes[0].spines[["top", "right", "bottom"]].set_visible(False)
    axes[0].invert_yaxis()

    matrix = metadata["test_metrics"]["confusion_matrix"]
    matrix_values = np.array(
        [
            [matrix["true_negative"], matrix["false_positive"]],
            [matrix["false_negative"], matrix["true_positive"]],
        ]
    )
    axes[1].imshow(matrix_values, cmap="Blues")
    axes[1].set_title("Selected model: final test set", loc="left", fontweight="bold")
    axes[1].set_xticks([0, 1], ["Predicted\nnot delayed", "Predicted\ndelayed"])
    axes[1].set_yticks([0, 1], ["Actually\nnot delayed", "Actually\ndelayed"])
    threshold = matrix_values.max() / 2
    for row in range(2):
        for column in range(2):
            value = matrix_values[row, column]
            axes[1].text(
                column,
                row,
                f"{value:,}",
                ha="center",
                va="center",
                fontsize=16,
                fontweight="bold",
                color="white" if value > threshold else "#111827",
            )
    figure.suptitle(
        "Synthetic operational delay model evaluation",
        fontsize=16,
        fontweight="bold",
    )
    figure.savefig(output_path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def save_training_outputs(
    model: Pipeline,
    metadata: dict[str, Any],
    model_path: Path = DEFAULT_MODEL_PATH,
    metrics_path: Path = DEFAULT_METRICS_PATH,
    report_path: Path = DEFAULT_REPORT_PATH,
    chart_path: Path = DEFAULT_CHART_PATH,
) -> None:
    """Persist the selected pipeline and evaluation artifacts.

    Args:
        model: Selected fitted model pipeline.
        metadata: Model comparison and test metrics.
        model_path: Destination joblib model file.
        metrics_path: Destination machine-readable JSON file.
        report_path: Destination human-readable Markdown file.
        chart_path: Destination evaluation PNG file.

    """
    for path in [model_path, metrics_path, report_path, chart_path]:
        path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    metrics_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    report_path.write_text(build_evaluation_report(metadata), encoding="utf-8")
    create_evaluation_chart(metadata, chart_path)


def _parse_args() -> argparse.Namespace:
    """Parse command-line options for model training.

    Returns:
        Parsed data and model paths.

    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    return parser.parse_args()


def main() -> None:
    """Run the complete training, selection, evaluation, and save workflow."""
    args = _parse_args()
    referrals = pd.read_csv(args.data)
    splits = split_by_patient(referrals)
    selected_name, model, metadata = train_and_evaluate(splits)
    save_training_outputs(model, metadata, model_path=args.model)

    test = metadata["test_metrics"]
    print(f"Selected model: {selected_name}")
    print(f"Attention threshold: {metadata['decision_threshold']:.3f}")
    print(f"Test ROC-AUC: {test['roc_auc']:.3f}")
    print(f"Test recall: {test['recall']:.1%}")
    print(f"Test false-negative rate: {test['false_negative_rate']:.1%}")
    print(f"Saved complete pipeline to {args.model}")


if __name__ == "__main__":
    main()
