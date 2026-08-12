# Delay model evaluation

> This model predicts synthetic operational delay risk. It does not diagnose patients, determine medical necessity, or infer urgency.

## Patient-grouped split

- Training: **6,000** referrals (45.8% delayed)
- Validation: **2,000** referrals (45.9% delayed)
- Test: **2,000** referrals (45.9% delayed)
- Patient overlap between partitions: **0**

## Validation comparison

| Model | Accuracy | Precision | Recall | F1 | F2 | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| logistic_regression | 70.8% | 69.5% | 64.6% | 66.9% | 65.5% | 0.770 |
| random_forest | 69.2% | 65.5% | 69.5% | 67.4% | 68.6% | 0.755 |

F2 weights recall more heavily than precision. It is used for model selection because missed high-risk referrals are especially costly.

Selected model: **random_forest**

## Attention-threshold tuning

The selected model's threshold was tuned using validation data only. The chosen threshold is **0.430**, targeting at least **80%** recall.

- Tuned validation precision: **61.1%**
- Tuned validation recall: **80.2%**
- Tuned validation F2: **75.5%**

## Final test metrics

- Accuracy: **66.3%**
- Precision: **60.4%**
- Recall: **77.0%**
- F1: **67.7%**
- F2: **73.0%**
- ROC-AUC: **0.734**
- False-negative rate: **23.0%**

## Final test confusion matrix

| | Predicted not delayed | Predicted delayed |
| --- | ---: | ---: |
| Actually not delayed | 620 | 463 |
| Actually delayed | 211 | 706 |

The threshold was selected before this final test evaluation. The test results were not used to tune it.
