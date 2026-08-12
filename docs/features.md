# Feature engineering reference

Feature engineering converts raw operational facts into signals that are easier
for a model to learn. All formulas are deterministic and use synthetic data only.

## Engineered features

| Feature | Definition | Range or values |
|---|---|---|
| `missing_document_count` | Number of missing signature, clinical-note, and lab fields. | 0–3 |
| `has_missing_critical_document` | `True` when any of the three prototype-required documents is missing. | Boolean |
| `authorization_blocked` | Authorization is required and its status is `not_started` or `denied`. | Boolean |
| `days_over_expected_auth_time` | Days since receipt minus payer average, floored at zero, for an open authorization. | 0+ days |
| `contact_failure_rate` | Missed patient calls divided by contact attempts; zero when there were no attempts. | 0–1 |
| `payer_friction_score` | Weighted authorization time, denial rate, and extra-document rate. | 0–100 |
| `patient_friction_score` | Weighted scheduling difficulty, contact-failure rate, and assistance workflow. | 0–100 |
| `referral_age_bucket` | Groups days since clinic receipt into `0-2`, `3-5`, `6-10`, and `11+`. | Category |

The payer-friction score uses fixed operational reference ranges rather than
minimum and maximum values learned from the dataset:

```text
100 × (
    45% × clipped(average authorization days ÷ 10)
  + 30% × clipped(prior-authorization denial rate ÷ 0.25)
  + 25% × clipped(extra-document rate ÷ 0.50)
)
```

The patient-friction score is:

```text
100 × (
    45% × scheduling difficulty
  + 35% × contact failure rate
  + 20% × financial-assistance workflow
)
```

These weights are transparent prototype assumptions, not clinical or actuarial
estimates. They can be reviewed and revised with operational stakeholders.

## Model input boundaries

The delay model excludes:

- `referral_id` and `patient_id`, because identifiers should not become predictors;
- `treatment_delayed`, because it is the prediction target;
- `delay_days`, because it is only known after the outcome;
- raw payer identity and its three redundant profile metrics, using the consolidated
  `payer_friction_score` instead;
- `clinical_priority`, because clinician-supplied urgency belongs in the later
  priority-ranking calculation rather than the operational delay prediction.

## Preprocessing

The scikit-learn `ColumnTransformer` applies different treatment by data type:

- numeric features: fill missing values with the median, then standardize;
- categorical features: fill with the most common value, then one-hot encode;
- binary features: convert `True`/`False` to `1.0`/`0.0`, then fill missing values.

The preprocessor must be fitted only on the training split. Fitting it on the full
dataset before evaluation would allow information from the test set to influence
the model and create evaluation leakage.
