# Infusion Treatment Delay Risk Triage

An end-to-end machine-learning prototype that uses **synthetic infusion referral
data** to predict operational treatment-delay risk, rank referrals for staff
review, explain likely workflow blockers, and recommend deterministic next
actions through an interactive Streamlit dashboard.

> [!IMPORTANT]
> This educational prototype predicts operational workflow delay only. It does
> not diagnose patients, determine medical necessity, assign clinical urgency,
> or replace clinical judgment. All records, payers, and outcomes are fictional.

## What the system does

```text
Synthetic referrals
    -> feature engineering and preprocessing
    -> delay probability from a validated classifier
    -> transparent priority score
    -> ranked operations work queue
    -> observable reasons and deterministic recommended actions
```

The model estimates the probability that a referral will encounter an
operational delay. A separate, transparent ranking policy combines that
probability with clinician-supplied priority and referral age. Staff can then
filter the work queue and review the evidence behind each flag.

## Dashboard

The Streamlit application provides:

- a ranked queue of 10,000 synthetic referrals;
- filters for risk category, payer, medication, and authorization status;
- delay probabilities, risk categories, and priority-score components;
- staff-readable explanations grounded in observable referral fields; and
- deterministic operational actions rather than generative-LLM output.

## Model results

Logistic regression and random forest candidates were compared on a
patient-grouped validation set. Random forest was selected using recall-weighted
F2, and its attention threshold was tuned on validation data only.

| Final test metric | Result |
| --- | ---: |
| Precision | 60.4% |
| Recall | 77.0% |
| F1 | 67.7% |
| F2 | 73.0% |
| ROC-AUC | 0.734 |
| False-negative rate | 23.0% |

![Model comparison and confusion matrix](reports/figures/model_evaluation.png)

These results measure performance against outcomes deliberately generated for
this synthetic exercise. They are not evidence of clinical or production
performance.

## Quick start on Windows

The project requires Python 3.11 or newer.

```powershell
git clone https://github.com/luketwilson1/delay-risk-triage.git
cd delay-risk-triage
python -m venv .venv
.\.venv\Scripts\python -m pip install --upgrade pip
.\.venv\Scripts\python -m pip install -r requirements-dev.txt
```

Generated data and fitted model binaries are intentionally excluded from Git.
Rebuild them locally in this order:

```powershell
.\.venv\Scripts\python -m src.generate_data
.\.venv\Scripts\python -m src.eda
.\.venv\Scripts\python -m src.train
.\.venv\Scripts\python -m src.predict
.\.venv\Scripts\python -m src.explain
```

Launch the dashboard:

```powershell
scripts\run_dashboard.cmd
```

Then open [http://localhost:8501](http://localhost:8501).

## Engineering decisions

- **No target leakage:** `treatment_delayed` and the post-outcome field
  `delay_days` are excluded from model inputs.
- **Patient-grouped evaluation:** repeated referrals for one synthetic patient
  remain in the same 60/20/20 train, validation, or test partition.
- **Pipeline-safe preprocessing:** imputation, scaling, and one-hot encoding are
  fitted inside the scikit-learn pipeline using training data only.
- **Recall-aware selection:** F2 reflects the higher operational cost assigned to
  missing an at-risk referral, while precision exposes staff review burden.
- **Separation of concerns:** the model predicts delay; clinician-supplied
  priority and referral age affect only the subsequent queue ranking.
- **Auditable actions:** recommended actions are deterministic mappings from
  observable blockers, not unconstrained generated text.

Detailed references:

- [Synthetic data dictionary](docs/data_dictionary.md)
- [Feature engineering](docs/features.md)
- [Risk and ranking policy](docs/risk_scoring.md)
- [Explanation design](docs/explainability.md)
- [Exploratory analysis](reports/eda_summary.md)
- [Complete model evaluation](reports/model_evaluation.md)

## Repository layout

```text
app/            Streamlit dashboard
data/           Generated synthetic data location
docs/           Data, feature, scoring, and explanation references
models/         Generated fitted-model location
reports/        Reproducible analysis and evaluation outputs
scripts/        Convenience launchers
src/            Data, modeling, scoring, and explanation modules
tests/          Automated unit and integration tests
```

## Development checks

```powershell
.\.venv\Scripts\python -m ruff check .
.\.venv\Scripts\python -m pytest
```

GitHub Actions runs the same checks for every push and pull request.

## Production limitations

Before real-world use, this system would require an agreed operational delay
definition, representative historical data, temporal and external validation,
probability calibration, subgroup and fairness analysis, privacy and security
controls, EHR integration, drift monitoring, and a prospective human-reviewed
pilot measuring whether interventions actually reduce delays.
