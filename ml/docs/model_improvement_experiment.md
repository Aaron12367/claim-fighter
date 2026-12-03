# Ombudsman model improvement experiment (v2)

**Status:** experimental. **Default production model unchanged.**

This report documents an additive improvement experiment for predicting
`P(ombudsman overturns rejection)` with `upheld=0`, `overturned=1`.
It does **not** replace the current working v1 model in `models/`.

## Corrected evaluation protocol

The holdout protocol was corrected after verification found that holdout metrics were previously
computed inside the per-model candidate loop. The corrected protocol is:

- Stratified 80/20 split before any preprocessing/feature building.
- All candidate-model tuning and evaluation during selection uses **training-set 5-fold stratified CV only**.
- No holdout evaluation occurs inside the candidate-model loop (`candidate_loop_holdout_evaluations=0`).
- After CV-based selection, the holdout is evaluated **exactly once per selected experiment**: A, B, C.
- `holdout_predictions.csv` is written during the overall-best selected experiment’s final holdout pass; no additional holdout prediction pass is run.
- Majority baseline holdout is evaluated once, outside the candidate loop.
- Holdout metrics do not influence model selection.

Regenerated run protocol evidence from `models/ombudsman_v2/experiment_results.json`:

```json
{
  "candidate_loop_holdout_evaluations": 0,
  "selected_experiment_holdout_evaluations": {
    "A": 1,
    "B": 1,
    "C": 1
  },
  "total_selected_experiment_holdout_evaluations": 3,
  "majority_baseline_holdout_evaluations": 1,
  "holdout_predictions_written_during_final_pass": true,
  "holdout_used_for_selection": false
}
```

## Executive summary

- **Dataset:** 3,000 synthetic claims (`data/ombudsman_v2/claims.csv`), generated
  by `src/generate_ombudsman_v2.py` with seed 2026. Every row is marked
  `is_synthetic_label=True`, `label_source=synthetic_ombudsman_v2`,
  `label_rule_version=v2.1_threshold_flip_0.08`. These are **not** verified
  IRDAI or Insurance Ombudsman decisions.
- **Split:** stratified 80/20 holdout (2400 train / 600 test), random_state=42.
  No claim_id overlap; 0 exact duplicate rows; 0 near-duplicate signature rows.
- **Selection:** stratified 5-fold CV on the training split only; hyperparameters
  tuned on training folds only; holdout untouched until final selected-experiment evaluation.
- **80% accuracy?** Yes, but **only in Experiment C** (Facts + insurer rejection reason + extended claim/policy details), where the selected XGBoost reaches 0.9117 holdout accuracy. **This result reflects the synthetic labelling rules and is not evidence of real-world ombudsman prediction accuracy.** Experiment B includes `rejection_reason` but reaches only 0.6817 accuracy; Experiment A (facts-only) reaches 0.6417. No facts-only model reached 80%.
- **Decision:** Do **not** promote any v2 model to default. v1 artifacts remain
  in `models/` and are backed up in `models/backup_ombudsman_v1/`.

## Task 1 — Dataset

| Property | Value |
|---|---|
| Rows | 3000 |
| Train / Holdout | 2400 / 600 |
| Positive rate (overturned=1) | 0.4997 |
| Exact duplicate rows | 0 |
| Near-duplicate signature rows | 0 |
| Train/test claim_id overlap | 0 |
| Label rule | `v2.1_threshold_flip_0.08` |
| Label flip rate | 0.08 (documented synthetic discretion assumption) |

Generator: `src/generate_ombudsman_v2.py`. Label logic: documented reversal score from reason + mitigating facts, thresholded at 0.5, then flipped with probability 0.08. The 8% flip is a synthetic discretion assumption, not estimated from real ombudsman decisions. Bernoulli pilot preserved as `data/ombudsman_v2/claims_pilot_bernoulli.csv` / `models/ombudsman_v2_pilot_bernoulli/`.

## Leakage protection (Task 5)

- Stratified split before any imputation/encoding/scaling/vectorization.
- All preprocessors fit inside sklearn Pipelines during CV/training folds only.
- Excluded from all feature sets: target/outcome/decision fields, identifiers/PII, synthetic metadata, and `claim_description`.
- `overturn_probability` / generated label score is **never** used as a feature; only oracle diagnostic after labels are loaded.
- No duplicate or near-duplicate signature rows; no train/test claim_id overlap.
- Test labels not modified.

## Feature experiments (Task 2)

### Experiment A — Facts only

Core claim facts. Excludes rejection_reason, diagnosis, documentation details, waiting-period details and all outcome fields.

- Numeric columns (26): `age, annual_income_inr, bmi, alcohol_units_per_week, stress_level_score, sum_insured, policy_tenure_months, past_claims_count, hospital_bill_amount, pre_hospitalization_expense, post_hospitalization_expense, non_payable_items, deductible_amount, co_pay_amount, total_claim_amount, claim_to_sum_ratio, non_payable_share, severity, icu_days, length_of_stay, cashless_claim, has_diabetes, has_hypertension, family_history_cardiac, is_high_end_room, pre_existing_proxy`
- Categorical columns (11): `gender, marital_status, occupation_type, tobacco_usage, physical_activity_level, diet_type, policy_type, hospital_tier, hospital_type, room_category, agent_channel`
- Text variant for NB: facts-only text variant A

### Experiment B — Facts + insurer rejection reason

Experiment A plus the insurer's stated rejection reason. The reason is known before ombudsman adjudication, but the synthetic label is generated partly from it, so this may measure rule reproduction.

> **Caveat:** `rejection_reason` is available before ombudsman adjudication, but because the current synthetic labels are generated partly from that reason, this experiment may measure rule reproduction rather than real-world ombudsman prediction accuracy.

- Numeric columns (26): `age, annual_income_inr, bmi, alcohol_units_per_week, stress_level_score, sum_insured, policy_tenure_months, past_claims_count, hospital_bill_amount, pre_hospitalization_expense, post_hospitalization_expense, non_payable_items, deductible_amount, co_pay_amount, total_claim_amount, claim_to_sum_ratio, non_payable_share, severity, icu_days, length_of_stay, cashless_claim, has_diabetes, has_hypertension, family_history_cardiac, is_high_end_room, pre_existing_proxy`
- Categorical columns (12): `gender, marital_status, occupation_type, tobacco_usage, physical_activity_level, diet_type, policy_type, hospital_tier, hospital_type, room_category, agent_channel, rejection_reason`
- Text variant for NB: facts-only text variant B

### Experiment C — Facts + reason + extended claim/policy details

Experiment B plus legitimate pre-adjudication details: clinical diagnosis, documentation completeness, waiting-period facts, disclosure, room eligibility/necessity and rider cover. Some of these details also drive the synthetic label, so this is not evidence of real-world ombudsman accuracy.

> **Caveat:** `rejection_reason` is available before ombudsman adjudication, but because the current synthetic labels are generated partly from that reason, this experiment may measure rule reproduction rather than real-world ombudsman prediction accuracy.

- Numeric columns (41): `age, annual_income_inr, bmi, alcohol_units_per_week, stress_level_score, sum_insured, policy_tenure_months, past_claims_count, hospital_bill_amount, pre_hospitalization_expense, post_hospitalization_expense, non_payable_items, deductible_amount, co_pay_amount, total_claim_amount, claim_to_sum_ratio, non_payable_share, severity, icu_days, length_of_stay, cashless_claim, has_diabetes, has_hypertension, family_history_cardiac, is_high_end_room, pre_existing_proxy, waiting_period_months, ped_waiting_period_months, waiting_period_served, ped_waiting_served, waiting_period_applicable, condition_disclosed, room_upgrade, room_upgrade_medically_necessary, lower_room_available, has_pre_existing_condition, claim_exceeds_sum_insured, documentation_completeness, essential_document_missing, missing_documents_count, policy_rider`
- Categorical columns (16): `gender, marital_status, occupation_type, tobacco_usage, physical_activity_level, diet_type, policy_type, hospital_tier, hospital_type, room_category, agent_channel, rejection_reason, room_rent_limit, diagnosis_group, diagnosis_code, documentation_status`
- Text variant for NB: facts-only text variant C

## Models and tuning (Task 3)

Models compared in every experiment: TF-IDF + MultinomialNB, Decision Tree, Random Forest, XGBoost, Logistic Regression.

- StratifiedKFold(n_splits=5, shuffle=True, random_state=42) on training split only.
- `RandomizedSearchCV(..., scoring="f1", cv=cv, refit=True, random_state=42)` on training split only.
- Selection score = `0.50*CV_F1_mean + 0.30*CV_ROC_AUC_mean + 0.20*CV_Recall_mean`.
- Degeneracy guard rejects candidates with ROC-AUC < 0.55 or precision too close to positive rate.
- Final holdout evaluated once per selected experiment after selection; non-selected candidates have no holdout evaluation by protocol.

## Results (Task 4)

### Majority baseline / oracle ceiling

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | CM (TN,FP,FN,TP) |
|---|---:|---:|---:|---:|---:|---|
| Majority baseline (holdout, final pass) | 0.5000 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 300,0,300,0 |
| Oracle rule ceiling (full dataset diagnostic) | 0.9210 | 0.9235 | 0.9179 | 0.9207 | 0.9228 | 1387,114,123,1376 |

The oracle is the generator’s own reversal score thresholded at 0.5. It is **not** a model feature and **not** deployable.

### Experiment A — Facts only

| Model | CV F1 mean±std | CV ROC-AUC mean±std | CV Rec mean±std | CV Acc mean±std | Eligible | Holdout Acc | Holdout Prec | Holdout Rec | Holdout F1 | Holdout ROC-AUC | CM (TN,FP,FN,TP) |
|---|---:|---:|---:|---:|:---:|---:|---:|---:|---:|---:|---|
| decision_tree | 0.6645±0.0163 | 0.6380±0.0247 | 0.7448±0.0550 | 0.6250±0.0176 | yes | — | — | — | — | — | not evaluated (protocol) |
| random_forest | 0.6686±0.0197 | 0.6871±0.0090 | 0.7098±0.0361 | 0.6488±0.0209 | yes | 0.6417 | 0.6316 | 0.6800 | 0.6549 | 0.6934 | 181,119,96,204 |
| xgboost | 0.6595±0.0137 | 0.6789±0.0101 | 0.7039±0.0324 | 0.6371±0.0142 | yes | — | — | — | — | — | not evaluated (protocol) |
| logistic_regression | 0.6023±0.0232 | 0.6287±0.0253 | 0.6097±0.0399 | 0.5983±0.0215 | yes | — | — | — | — | — | not evaluated (protocol) |
| nb_text | 0.5687±0.0290 | 0.5826±0.0362 | 0.5855±0.0438 | 0.5571±0.0261 | yes | — | — | — | — | — | not evaluated (protocol) |

**Selected (CV only):** `random_forest` — final holdout accuracy 0.6417, F1 0.6549, ROC-AUC 0.6934, recall 0.6800.  
**Selected-model 80% accuracy achieved:** No.

### Experiment B — Facts + insurer rejection reason

| Model | CV F1 mean±std | CV ROC-AUC mean±std | CV Rec mean±std | CV Acc mean±std | Eligible | Holdout Acc | Holdout Prec | Holdout Rec | Holdout F1 | Holdout ROC-AUC | CM (TN,FP,FN,TP) |
|---|---:|---:|---:|---:|:---:|---:|---:|---:|---:|---:|---|
| decision_tree | 0.6914±0.0243 | 0.7453±0.0129 | 0.7123±0.0478 | 0.6833±0.0150 | yes | 0.6817 | 0.6764 | 0.6967 | 0.6864 | 0.7462 | 200,100,91,209 |
| random_forest | 0.6922±0.0167 | 0.7644±0.0089 | 0.6622±0.0229 | 0.7058±0.0153 | yes | — | — | — | — | — | not evaluated (protocol) |
| xgboost | 0.6944±0.0228 | 0.7552±0.0084 | 0.6764±0.0417 | 0.7033±0.0139 | yes | — | — | — | — | — | not evaluated (protocol) |
| logistic_regression | 0.6700±0.0208 | 0.7222±0.0113 | 0.6397±0.0293 | 0.6854±0.0162 | yes | — | — | — | — | — | not evaluated (protocol) |
| nb_text | 0.6647±0.0315 | 0.6992±0.0289 | 0.6764±0.0461 | 0.6596±0.0287 | yes | — | — | — | — | — | not evaluated (protocol) |

**Selected (CV only):** `decision_tree` — final holdout accuracy 0.6817, F1 0.6864, ROC-AUC 0.7462, recall 0.6967.  
**Selected-model 80% accuracy achieved:** No.

### Experiment C — Facts + reason + extended claim/policy details

| Model | CV F1 mean±std | CV ROC-AUC mean±std | CV Rec mean±std | CV Acc mean±std | Eligible | Holdout Acc | Holdout Prec | Holdout Rec | Holdout F1 | Holdout ROC-AUC | CM (TN,FP,FN,TP) |
|---|---:|---:|---:|---:|:---:|---:|---:|---:|---:|---:|---|
| decision_tree | 0.8661±0.0240 | 0.8929±0.0149 | 0.8482±0.0339 | 0.8692±0.0223 | yes | — | — | — | — | — | not evaluated (protocol) |
| random_forest | 0.8851±0.0098 | 0.9124±0.0145 | 0.8741±0.0150 | 0.8867±0.0098 | yes | — | — | — | — | — | not evaluated (protocol) |
| xgboost | 0.8930±0.0104 | 0.9151±0.0124 | 0.8983±0.0230 | 0.8925±0.0098 | yes | 0.9117 | 0.9215 | 0.9000 | 0.9106 | 0.9315 | 277,23,30,270 |
| logistic_regression | 0.7856±0.0136 | 0.8521±0.0211 | 0.7923±0.0297 | 0.7842±0.0095 | yes | — | — | — | — | — | not evaluated (protocol) |
| nb_text | 0.6811±0.0288 | 0.7371±0.0245 | 0.6773±0.0393 | 0.6833±0.0297 | yes | — | — | — | — | — | not evaluated (protocol) |

**Selected (CV only):** `xgboost` — final holdout accuracy 0.9117, F1 0.9106, ROC-AUC 0.9315, recall 0.9000.  
**Selected-model 80% accuracy achieved:** Yes.

## Best hyperparameters

### Experiment A

- `decision_tree`: `{"model__class_weight": "balanced", "model__criterion": "gini", "model__max_depth": 4, "model__min_samples_leaf": 5}`
- `random_forest`: `{"model__class_weight": null, "model__max_depth": 6, "model__max_features": 0.5, "model__min_samples_leaf": 10, "model__n_estimators": 200}`
- `xgboost`: `{"model__colsample_bytree": 0.8, "model__learning_rate": 0.03, "model__max_depth": 2, "model__n_estimators": 250, "model__reg_lambda": 1.0, "model__scale_pos_weight": 1.0, "model__subsample": 1.0}`
- `logistic_regression`: `{"model__C": 0.01, "model__class_weight": "balanced", "model__solver": "liblinear"}`
- `nb_text`: `{"nb__alpha": 2.0, "nb__fit_prior": false, "tfidf__max_features": 10000, "tfidf__min_df": 2, "tfidf__ngram_range": [1, 2], "tfidf__sublinear_tf": true}`

### Experiment B

- `decision_tree`: `{"model__class_weight": "balanced", "model__criterion": "gini", "model__max_depth": 10, "model__min_samples_leaf": 40}`
- `random_forest`: `{"model__class_weight": null, "model__max_depth": null, "model__max_features": 0.5, "model__min_samples_leaf": 2, "model__n_estimators": 400}`
- `xgboost`: `{"model__colsample_bytree": 0.8, "model__learning_rate": 0.1, "model__max_depth": 2, "model__n_estimators": 250, "model__reg_lambda": 1.0, "model__scale_pos_weight": 1.0, "model__subsample": 1.0}`
- `logistic_regression`: `{"model__C": 10.0, "model__class_weight": null, "model__solver": "liblinear"}`
- `nb_text`: `{"nb__alpha": 2.0, "nb__fit_prior": false, "tfidf__max_features": 10000, "tfidf__min_df": 2, "tfidf__ngram_range": [1, 2], "tfidf__sublinear_tf": true}`

### Experiment C

- `decision_tree`: `{"model__class_weight": "balanced", "model__criterion": "gini", "model__max_depth": 8, "model__min_samples_leaf": 10}`
- `random_forest`: `{"model__class_weight": null, "model__max_depth": null, "model__max_features": 0.5, "model__min_samples_leaf": 2, "model__n_estimators": 400}`
- `xgboost`: `{"model__colsample_bytree": 1.0, "model__learning_rate": 0.03, "model__max_depth": 4, "model__n_estimators": 350, "model__reg_lambda": 1.0, "model__scale_pos_weight": 1.0, "model__subsample": 0.8}`
- `logistic_regression`: `{"model__C": 0.1, "model__class_weight": null, "model__solver": "liblinear"}`
- `nb_text`: `{"nb__alpha": 2.0, "nb__fit_prior": false, "tfidf__max_features": 10000, "tfidf__min_df": 2, "tfidf__ngram_range": [1, 2], "tfidf__sublinear_tf": true}`

## Model selection and promotion (Task 6)

- Overall best by CV selection score: **Experiment C / xgboost** (CV selection score 0.9007).
- Final holdout (single evaluation): accuracy 0.9117, precision 0.9215, recall 0.9000, F1 0.9106, ROC-AUC 0.9315.
- **Default model changed:** No.
- **Reason:** The v2 dataset is a new synthetic regime with a different label generator and 3,000 rows, so its metrics are not directly comparable to the 400-row v1 model. The v2 candidate is saved separately. Any 80%+ result that depends on rejection_reason is rule reproduction, not evidence of real-world ombudsman accuracy.

### Why C is not promoted despite >80%

Experiment C reaches 91.17% accuracy because it includes `rejection_reason` and extended claim/policy fields that are direct inputs to the synthetic label rule. This is **rule reproduction on synthetic data**, not evidence of real-world ombudsman prediction accuracy. The same caveat applies to Experiment B.

## Limitations

- Labels are synthetic rule-proxies (`v2.1_threshold_flip_0.08`), not verified IRDAI/ombudsman decisions.
- The 8% flip rate is an assumed discretion parameter, not estimated from data.
- B/C accuracy overstates real-world performance because rejection reason and related fields drive the synthetic label.
- The 600-row holdout is a useful sanity check but not a substitute for real adjudication data.
- No external/real ombudsman dataset was available for validation.
- Facts-only signal (A) is modest (~0.64 accuracy, ~0.69 AUC).

## Reproduction

```bash
.venv/bin/python -m src.generate_ombudsman_v2 --rows 3000 --seed 2026
.venv/bin/python -m src.experiment_ombudsman_v2
make test
```

## Artifacts

- `data/ombudsman_v2/claims.csv` — primary v2 dataset
- `data/ombudsman_v2/claims_pilot_bernoulli.csv` — preserved pilot
- `models/ombudsman_v2/experiment_results.json` — full CV metrics, selected holdout metrics, params, split, protocol evidence
- `models/ombudsman_v2/best_model_overall.joblib` — best v2 candidate (not promoted)
- `models/ombudsman_v2/holdout_predictions.csv` — overall-best holdout predictions, written during final pass
- `models/backup_ombudsman_v1/` — untouched v1 backup
