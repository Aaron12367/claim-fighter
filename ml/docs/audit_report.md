# Audit report: synthetic claim-status labels

> Scope: this report covers the 8,000-row `claim_status` audit only. The
> separate 400-row synthetic ombudsman experiment is documented in
> [`ombudsman_experiment.md`](ombudsman_experiment.md).

## Verdict

The reported **97.6%** result is **not genuine generalisation** on the supplied `claim_status` target. It came from a rule-proxy relabelling experiment in which the target was generated from the same features used by the model, and from including `rejection_reason`, which is the rule output itself.

On the honest `claim_status` target, the best leakage-free model reaches **0.6956** accuracy, essentially the majority-class baseline (**0.6955**), with ROC-AUC in the **0.49-0.53** range. There is no material signal in the supplied labels.

## Dataset and target

- Dataset: `/Users/chrisdsouza/ml_rl/src/indian_health_insurance_claims_with_synthetic_labels.csv`
- Rows: `8,000`
- Target: `claim_status`
- Positive class: `claim_status == 'approved' (rejection overturned proxy)`
- Positive rate: `0.6955` (69.55%)
- `approved` is positive because the project semantics are P(ombudsman overturns the rejection). Flipping the positive class to `rejected` would invert the confusion matrix and make the majority baseline `0.3045`; it would not change ROC-AUC or the conclusion.

## Split performed before preprocessing

- Stratified 80/20 split, seed `42`
- Train rows: `6,400`
- Test rows: `1,600`
- Train positive rate: `0.6955`; test positive rate: `0.6956`
- Imputers, one-hot encoders and scalers are fitted inside a `sklearn.Pipeline` / `ColumnTransformer` on the training fold only.
- Only deterministic row-wise features (tenure, ratios, severity, pre-existing proxy, room upgrade) are computed before the split; they use no cross-row statistics.

## Excluded columns

Always excluded from X:

- `claim_status`
- `approval_status`
- `claim_decision`
- `rejection_reason`
- `denial_reason`
- `label_source`
- `is_synthetic_label`
- `synthetic_rejection_probability`
- `policy_id`
- `hospital_name`

Post-adjudication financial fields are excluded from the strict feature set and only re-added in the extended sensitivity run:

- `non_payable_items`
- `deductible_amount`
- `co_pay_amount`
- `total_claim_amount`

Key leakage findings:

- `rejection_reason` missing rate: target `0` = `0.0000`, target `1` = `1.0000`. Missingness alone separates the classes.
- `denial_reason` missing rate: target `0` = `0.0000`, target `1` = `1.0000`. Missingness alone separates the classes.
- `approval_status` equals `claim_status` for `1.0000` of rows.
- `claim_decision` equals `claim_status` for `1.0000` of rows.
- `synthetic_rejection_probability` univariate ROC-AUC vs the target: `0.4334`.
- `synthetic_rejection_probability` is generated from financial fields: linear R^2 = `0.7697`.

Target-rule leakage check: `synthetic_rejection_probability` is generated from the financial fields, so those fields are leakage for that generated score. However, the actual `claim_status` target is only weakly related to it (ROC-AUC `0.4334` with positive = approved), and the strongest financial univariate AUCs are only about 0.46-0.49. The extended model reaches only ~0.52-0.53 ROC-AUC. Therefore `claim_status` does not appear to be deterministically generated from claim amount, sum insured, deductions or co-payment.

## Duplicate checks

- Exact duplicate feature rows in the full dataset: `0`
- Duplicate feature rows in train: `0`
- Duplicate feature rows in test: `0`
- Exact train/test feature-hash overlap: `0`
- `policy_id` overlap between train and test: `0`
- Duplicate `policy_id` values in the dataset: `0`

## Honest `claim_status` results

### Strict feature set

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | TN | FP | FN | TP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| logistic_regression | 0.6937 | 0.6951 | 0.9973 | 0.8192 | 0.4870 | 0 | 487 | 3 | 1110 |
| decision_tree | 0.6744 | 0.6930 | 0.9551 | 0.8032 | 0.4871 | 16 | 471 | 50 | 1063 |
| random_forest | 0.6956 | 0.6956 | 1.0000 | 0.8205 | 0.4881 | 0 | 487 | 0 | 1113 |
| xgboost | 0.6881 | 0.6948 | 0.9838 | 0.8144 | 0.4910 | 6 | 481 | 18 | 1095 |

Best by accuracy/F1: **random_forest** (accuracy `0.6956`, F1 `0.8205`, ROC-AUC `0.4881`).

### Extended feature set

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | TN | FP | FN | TP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| logistic_regression | 0.6925 | 0.6949 | 0.9946 | 0.8182 | 0.5219 | 1 | 486 | 6 | 1107 |
| decision_tree | 0.6737 | 0.6990 | 0.9326 | 0.7991 | 0.5341 | 40 | 447 | 75 | 1038 |
| random_forest | 0.6956 | 0.6956 | 1.0000 | 0.8205 | 0.5210 | 0 | 487 | 0 | 1113 |
| xgboost | 0.6950 | 0.7002 | 0.9820 | 0.8175 | 0.5096 | 19 | 468 | 20 | 1093 |

Best by accuracy/F1: **random_forest** (accuracy `0.6956`, F1 `0.8205`, ROC-AUC `0.5210`).

## What was wrong with the previous pipeline

1. `src/train_structured.py` called `fit_preprocess(clean_frame)` on the full dataset before `train_test_split()`. Imputation medians, categorical modes and one-hot category sets were therefore learned from the test fold as well as the train fold.
2. `src/preprocess.py` included `rejection_reason` as a model feature. On the honest data that column is missing for every approved claim and present for every rejected claim, so its missingness alone reveals the target.
3. The 97.6% run did not use `claim_status` at all. `src/prepare_external_dataset.py --label-source irdai_proxy` relabelled the rows with the IRDAI rule proxy, and the proxy label is a direct function of `rejection_reason` plus the financial fields. The model learned the hand-written rule.
4. `src/train_text.py` used `claim_description`. In the proxy mode that description is built by `build_claim_description()` from `rejection_reason`, so TF-IDF + Naive Bayes also saw the rule output in the text.
5. The old comparison also included `synthetic_rejection_probability` and other decision-derived fields in the candidate feature space.

The corrected pipeline in this module splits first, fits every imputer/encoder/scaler inside a `Pipeline`, and excludes all of the columns above.

## Control experiment: where the 97.6% came from

Same pipeline applied to `/Users/chrisdsouza/ml_rl/data/external/claims_proxy_labeled.csv` with target `ombudsman_ruling == 'overturned'` (positive rate `0.6764`).

| Configuration | Model | Accuracy | F1 | ROC-AUC |
| --- | --- | ---: | ---: | ---: |
| with_rejection_reason | logistic_regression | 0.9756 | 0.9821 | 0.9657 |
| with_rejection_reason | random_forest | 0.9756 | 0.9821 | 0.9699 |
| without_rejection_reason | logistic_regression | 0.8881 | 0.9175 | 0.9367 |
| without_rejection_reason | random_forest | 0.9350 | 0.9536 | 0.9602 |

Including `rejection_reason` reproduces the old ~97.6% result. That column is the rule output: the proxy label is `overturned` exactly when the reason is `room_rent_upgrade` or `insufficient_documentation` (with 2% noise). The model is therefore reading the answer key.

Even without `rejection_reason`, the proxy labels remain highly predictable because the rule is a deterministic function of features such as tenure, pre-existing conditions, non-payable share, room category, cashless flag and claim-to-sum-insured ratio. That is rule reproduction, not real-world generalisation.

## Limitations of the synthetic labels

1. `claim_status` is synthetic and nearly independent of the observable features. The best honest ROC-AUC is roughly 0.49-0.53, which is indistinguishable from random ranking.
2. `rejection_reason` and `denial_reason` are populated only for rejected claims. Using them, or their missingness, is direct label leakage.
3. `synthetic_rejection_probability` is generated from financial fields and is not an independent ground truth. It is excluded.
4. `non_payable_items`, `deductible_amount`, `co_pay_amount` and `total_claim_amount` are adjudication outputs. They are excluded from the strict audit; the extended run shows they only lift ROC-AUC to roughly 0.52-0.53.
5. The 97.6% number is reproducible only by relabelling the data with the IRDAI rule proxy. It must not be presented as evidence that the supplied labels are predictable.
6. A real deployment needs real adjudicated outcomes (insurer decision plus appeal/ombudsman outcome), not rule-generated labels.

No test labels were changed, no rows were removed to improve the score, and no accuracy target was imposed. The numbers above are the honest held-out results.

## Reproduce

```bash
cd /Users/chrisdsouza/ml_rl
make audit-claim-status
```

Artifacts: `models/audit/audit_results.json`, `models/audit/feature_sets.json`, `models/audit/split.json`, `models/audit/best_strict_pipeline.joblib`.
