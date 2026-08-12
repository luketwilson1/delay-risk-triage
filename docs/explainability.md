# Explanation policy

The explanation layer answers: **Why was this referral flagged for operational
delay risk?** It does not explain medical necessity, diagnose patients, or infer
clinical urgency.

## Two explanation layers

1. Deterministic rules identify observable operational conditions such as missing
   documents, blocked authorization, unsuccessful contact, or an older referral.
2. Local model-sensitivity checks replace one condition with a lower-friction
   reference and recalculate the model probability.

Example:

```text
Original referral probability: 78%
What-if physician signature were present: 66%
Estimated model sensitivity: +12 percentage points
```

This means the model's probability was 12 points lower in that controlled what-if
comparison. It does not prove that obtaining the signature would causally reduce
real-world delay by 12 points.

Each factor is changed independently. Because model features interact, sensitivity
values can overlap and must not be added together.

## Guardrails

- Every explanation sentence maps to a raw or engineered field.
- No LLM or paid API is required.
- Explanations do not invent missing facts.
- Clinical priority is not treated as a reason for the delay prediction.
- Low-risk cases without major blockers receive an explicit fallback message.
- Structured factor codes and evidence remain available for audit and testing.
- Missing documents are returned as a separate structured list.
- Ranked explanations retain the queue rank and transparent priority score.

The initial factor thresholds are transparent prototype policies and require
operational stakeholder review before any real-world use.
