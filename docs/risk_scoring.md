# Risk scoring and referral ranking policy

The delay model predicts operational delay probability. It does not diagnose a
patient, determine medical necessity, or infer clinical urgency.

## Risk categories

The HIGH threshold is selected using validation data: choose the threshold with
the best precision among those achieving at least 80% recall. The final test set
is not used during threshold selection.

```text
LOW     probability < 0.30
MEDIUM  probability >= 0.30 and < validation-tuned HIGH threshold
HIGH    probability >= validation-tuned HIGH threshold
```

The category describes predicted operational delay risk. It does not describe a
patient's medical condition or clinical priority.

## Priority score

The work-queue priority score is a transparent 0–100 policy:

```text
priority_score =
    delay probability × 65
  + clinician priority component × 25
  + referral age component × 10
```

Clinician priority values are externally supplied:

```text
routine        = 0.0 × 25 points
elevated       = 0.6 × 25 points
time_sensitive = 1.0 × 25 points
```

Referral age earns points linearly until 14 days, then saturates at 10 points.
The model does not create or modify the clinician-priority value.

All three score components are included in ranked output so operations staff can
audit why a referral appears at a particular position. The weights are prototype
policy choices requiring stakeholder review before real use.
