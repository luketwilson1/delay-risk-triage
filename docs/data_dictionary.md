# Synthetic referral data dictionary

Every row represents one fictional infusion referral. Names, identifiers, payer
profiles, operational statistics, and outcomes are generated and do not describe
real people or organizations.

| Field | Meaning |
|---|---|
| `referral_id` | Unique synthetic referral identifier. |
| `patient_id` | Synthetic patient identifier; a patient may have multiple referrals. |
| `age_group` | Broad synthetic age band rather than a precise birth date. |
| `diagnosis_category` | General category used to choose a plausible medication. |
| `medication` | Synthetic referral's requested infusion medication. |
| `payer` | Fictional insurance payer. |
| `prior_auth_required` | Whether prior authorization is required. |
| `prior_auth_status` | `not_required`, `not_started`, `pending`, `approved`, or `denied`. |
| `physician_signature_received` | Whether the signed order is present. |
| `clinical_notes_received` | Whether supporting clinical notes are present. |
| `labs_received` | Whether supporting laboratory results are present. |
| `days_since_referral_received` | Days since the infusion clinic received the referral. |
| `patient_contact_attempts` | Number of scheduling outreach attempts. |
| `missed_patient_calls` | Outreach attempts without a successful patient response. |
| `referring_office_avg_response_days` | Synthetic historical office response time. |
| `payer_avg_auth_days` | Synthetic historical authorization turnaround time. |
| `payer_prior_auth_denial_rate` | Synthetic historical fraction of prior authorizations denied. |
| `payer_extra_document_rate` | Synthetic historical fraction requiring more documents. |
| `patient_scheduling_difficulty` | Synthetic `low`, `medium`, or `high` scheduling friction. |
| `financial_assistance_needed` | Whether a financial-assistance workflow is needed. |
| `clinical_priority` | Priority supplied by a fictional qualified clinical workflow. |
| `treatment_delayed` | Simulated outcome and future model target. |
| `delay_days` | Simulated delay length; zero when treatment was not delayed. |

## Designed relationships

The generator raises delay probability when documentation is missing, prior
authorization is blocked, payer history indicates friction, the referral is
older, the referring office responds slowly, patient contact is unsuccessful,
or scheduling and financial-assistance workflows are difficult. Random noise
prevents any factor from guaranteeing an outcome.

These are simulation assumptions for an educational project, not empirical or
causal healthcare claims.

## Leakage warning

`treatment_delayed` is the prediction target. `delay_days` is known only after a
delay occurs. Both must be excluded from the future model's input features;
otherwise the model would effectively receive information about the answer.
