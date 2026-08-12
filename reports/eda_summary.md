# Exploratory data analysis

> This report analyzes entirely synthetic operational data. It does not evaluate medical necessity or infer clinical urgency.

## Data quality

- Rows: **10,000**
- Columns: **23 raw + 1 analysis-only bucket**
- Missing values: **0**
- Unique referral IDs: **10,000**
- Unique patient IDs: **7,862**
- Patients with multiple referrals: **1,824**

Repeated patients create a possible train/test leakage path. A later model split should keep all referrals for one patient in the same split.

## Class balance

- Delayed: **4,583 (45.8%)**
- Not delayed: **5,417 (54.2%)**

The target is reasonably balanced for an educational baseline. Accuracy still cannot be used alone because false negatives are operationally costly.

## Delay rate by payer

| payer | referrals | delay_rate |
| --- | --- | --- |
| Community Choice | 1,421 | 60.7% |
| Summit Care | 2,003 | 53.8% |
| Pioneer Benefit | 2,142 | 44.2% |
| Evergreen Mutual | 1,869 | 39.5% |
| Harbor Health | 2,565 | 37.3% |

These are fictional payer profiles. Their differences were deliberately generated and are not claims about real insurers.

## Delay rate by medication

| medication | referrals | delay_rate |
| --- | --- | --- |
| Vedolizumab | 1,530 | 48.2% |
| IVIG | 1,761 | 47.6% |
| Rituximab | 1,098 | 47.4% |
| Pembrolizumab | 1,092 | 47.0% |
| Natalizumab | 862 | 45.7% |
| Infliximab | 1,513 | 44.3% |
| Zoledronic acid | 1,267 | 43.2% |
| Iron sucrose | 877 | 41.5% |

Medication effects may partly reflect different prior-authorization requirements rather than a direct medication effect.

## Delay rate by prior-authorization status

| prior_auth_status | referrals | delay_rate |
| --- | --- | --- |
| approved | 2,875 | 28.4% |
| not_required | 1,454 | 35.6% |
| pending | 3,647 | 52.3% |
| not_started | 1,416 | 63.5% |
| denied | 608 | 72.9% |

## Delay rate by document status

| document | status | referrals | delay_rate |
| --- | --- | --- | --- |
| Physician signature | Present | 8,438 | 42.7% |
| Physician signature | Missing | 1,562 | 62.9% |
| Clinical notes | Present | 8,613 | 44.0% |
| Clinical notes | Missing | 1,387 | 57.3% |
| Labs | Present | 8,213 | 43.4% |
| Labs | Missing | 1,787 | 57.0% |

## Delay rate by referral age

| referral_age_bucket | referrals | delay_rate |
| --- | --- | --- |
| 0-2 days | 1,685 | 39.6% |
| 3-5 days | 3,217 | 42.4% |
| 6-10 days | 3,380 | 47.0% |
| 11+ days | 1,718 | 56.1% |

## Delay rate by scheduling difficulty

| patient_scheduling_difficulty | referrals | delay_rate |
| --- | --- | --- |
| low | 5,976 | 40.3% |
| medium | 2,835 | 51.0% |
| high | 1,189 | 61.1% |

## Delay rate by clinician-provided priority

| clinical_priority | referrals | delay_rate |
| --- | --- | --- |
| routine | 6,243 | 45.7% |
| elevated | 2,728 | 45.9% |
| time_sensitive | 1,029 | 46.5% |

Clinical priority was not used to generate delay outcomes. Its observed delay-rate spread is only **0.8%**, consistent with random variation. It will influence later operational ranking, not define the prediction target.

## Numeric correlations with delay

| field | correlation |
| --- | --- |
| payer_prior_auth_denial_rate | 16.8% |
| payer_extra_document_rate | 16.8% |
| payer_avg_auth_days | 16.8% |
| missed_patient_calls | 14.2% |
| days_since_referral_received | 12.2% |
| referring_office_avg_response_days | 12.2% |
| patient_contact_attempts | 7.2% |

Correlation measures linear association, not causation. The post-outcome field `delay_days` is intentionally excluded because it would leak the answer.

## Main findings

1. Overall synthetic delay prevalence is **45.8%**.
2. Authorization denial reaches **72.9%** versus **28.4%** after approval.
3. Missing physician signatures show **62.9%** delay versus **42.7%** when present.
4. The highest-friction fictional payer is **Community Choice** at **60.7%**.
5. Referral age, missed calls, and scheduling difficulty all show the designed positive relationship with operational delay.

## Modeling cautions

- Exclude `treatment_delayed` and `delay_days` from model inputs.
- Split by `patient_id` so the same patient cannot appear in training and test data.
- Treat payer and medication patterns as synthetic assumptions, not external facts.
- The payer-history features have pairwise correlations from **99.6%** to **99.9%** because each payer has one fixed profile. They are redundant rather than independent signals.
- Evaluate recall and false negatives in addition to accuracy.
- Use `clinical_priority` only as clinician-provided context for later ranking.
