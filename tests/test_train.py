"""Tests for patient-grouped model training and evaluation."""

import numpy as np
from sklearn.linear_model import LogisticRegression

from src.generate_data import generate_referrals
from src.train import (
    build_model_pipeline,
    evaluate_classifier,
    select_attention_threshold,
    split_by_patient,
)


def test_patient_groups_do_not_overlap_between_splits() -> None:
    """One patient's referrals must remain in exactly one partition."""
    referrals = generate_referrals(row_count=1_000, seed=52)

    splits = split_by_patient(referrals)

    train_patients = set(splits.train["patient_id"])
    validation_patients = set(splits.validation["patient_id"])
    test_patients = set(splits.test["patient_id"])
    assert train_patients.isdisjoint(validation_patients)
    assert train_patients.isdisjoint(test_patients)
    assert validation_patients.isdisjoint(test_patients)
    assert len(splits.train) + len(splits.validation) + len(splits.test) == len(
        referrals
    )


def test_complete_pipeline_accepts_raw_referrals() -> None:
    """The model pipeline should engineer and preprocess raw referral fields."""
    referrals = generate_referrals(row_count=400, seed=61)
    inputs = referrals.drop(columns=["treatment_delayed", "delay_days"])
    target = referrals["treatment_delayed"].astype(int)
    model = build_model_pipeline(LogisticRegression(max_iter=1_000))

    model.fit(inputs, target)
    probabilities = model.predict_proba(inputs.iloc[:10])[:, 1]

    assert probabilities.shape == (10,)
    assert np.isfinite(probabilities).all()
    assert ((probabilities >= 0) & (probabilities <= 1)).all()


def test_evaluation_returns_required_metrics() -> None:
    """Evaluation should include classification and false-negative metrics."""
    referrals = generate_referrals(row_count=500, seed=71)
    train = referrals.iloc[:400]
    test = referrals.iloc[400:]
    train_inputs = train.drop(columns=["treatment_delayed", "delay_days"])
    test_inputs = test.drop(columns=["treatment_delayed", "delay_days"])
    model = build_model_pipeline(LogisticRegression(max_iter=1_000))
    model.fit(train_inputs, train["treatment_delayed"].astype(int))

    metrics = evaluate_classifier(
        model, test_inputs, test["treatment_delayed"].astype(int)
    )

    assert {
        "accuracy",
        "precision",
        "recall",
        "f1",
        "f2",
        "roc_auc",
        "false_negative_rate",
        "confusion_matrix",
    } <= set(metrics)
    assert 0 <= metrics["recall"] <= 1
    assert sum(metrics["confusion_matrix"].values()) == len(test)


def test_attention_threshold_meets_validation_recall_target() -> None:
    """Threshold tuning should meet recall while retaining useful precision."""
    referrals = generate_referrals(row_count=600, seed=81)
    train = referrals.iloc[:450]
    validation = referrals.iloc[450:]
    train_inputs = train.drop(columns=["treatment_delayed", "delay_days"])
    validation_inputs = validation.drop(columns=["treatment_delayed", "delay_days"])
    model = build_model_pipeline(LogisticRegression(max_iter=1_000))
    model.fit(train_inputs, train["treatment_delayed"].astype(int))

    threshold, metrics = select_attention_threshold(
        model,
        validation_inputs,
        validation["treatment_delayed"].astype(int),
        target_recall=0.80,
    )

    assert 0 <= threshold <= 1
    assert metrics["recall"] >= 0.80
