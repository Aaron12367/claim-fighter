# Shared JSON Contracts

These shapes are shared by Persons 1-5. Do not add or rename fields without updating this file.

## 1. Claim submission → ML

```json
{
  "claim_id": "CLM-0001",
  "amount": 151678.0,
  "diagnosis_code": "I10",
  "hospital_type": "tier_2",
  "policy_tenure_months": 26,
  "past_claims_count": 1,
  "claim_description": "Patient aged 58 with diagnosis code I10 was treated at a Tier 2 hospital...",
  "rejection_reason": "waiting_period",
  "insurer_decision": "rejected"
}
```

Accepted `rejection_reason` values:

```text
waiting_period
pre_existing_condition
non_payable_items
room_rent_upgrade
insufficient_documentation
claim_amount_exceeds_sum_insured
```

Additional Kaggle-style fields are accepted and improve feature quality, but are optional.

Note for the 400-row ombudsman experiment: `rejection_reason` and
`diagnosis_code` are still accepted in the payload because Person 2 needs the
reason for IRDAI retrieval, but the corrected structured risk model does
**not** use them. They are decision-derived and would leak the target. The
quick filter is trained on a facts-only description built from the claim facts.

## 2. ML output

```json
{
  "claim_id": "CLM-0001",
  "risk_score": 0.72,
  "model": "xgboost",
  "semantics": "P(ombudsman overturns rejection)",
  "flagged": true
}
```

Semantics:

- `risk_score ∈ [0, 1]`
- high score means the rejection looks weak and should be escalated
- `flagged = risk_score >= threshold` from `config/config.json`

When training on `src/indian_health_insurance_claims_with_synthetic_labels.csv`, the proxy mapping is:

```text
claim_status = approved  -> ombudsman_ruling = overturned
claim_status = rejected  -> ombudsman_ruling = upheld
```

This is a proxy, not a real ombudsman ruling. Leakage columns are removed before training.

Audit note: on the supplied `claim_status` target, the corrected leakage-free
pipeline reaches about **0.6956** accuracy, which is the majority-class
baseline (**0.6955**), with ROC-AUC around 0.49-0.53. There is no usable
signal in the supplied labels. See `docs/audit_report.md`.

The optional 90%+ demo mode relabels the same rows with IRDAI heuristics:

```bash
python3 -m src.prepare_external_dataset --label-source irdai_proxy
```

That mode is synthetic and must not be presented as supplied ground truth.
Its ~97.6% accuracy is rule reproduction: `rejection_reason` is the rule
output, and dropping it still leaves ~93.5% because the proxy label is a
deterministic function of the features.

Derived decision for logging:

```text
flag_for_review if flagged else no_flag
```

## 3. RAG result

```json
{
  "clause_id": "IRDAI-2022-HLTH-14",
  "clause_text": "...",
  "source": "IRDAI Health Insurance Regulations 2022-23.pdf",
  "score": 0.86
}
```

Rules:

- retrieve top 2-3 chunks by `rejection_reason`
- chunk length 200-400 words
- include `clause_id` and `source` in the final answer

## 4. Final decision

```json
{
  "claim_id": "CLM-0001",
  "decision": "escalate_to_ombudsman_review",
  "confidence": 0.81,
  "cited_regulation": "IRDAI-2022-HLTH-14",
  "reasoning": "The waiting-period exclusion appears weak because the policy had been active for 26 months."
}
```

Allowed decisions:

```text
uphold_rejection
escalate_to_ombudsman_review
request_more_documents
```

## 5. Outcome log

```json
{
  "claim_id": "CLM-0001",
  "model_decision": "flag_for_review",
  "risk_score": 0.72,
  "human_confirmed": true,
  "reward": 1,
  "resolved_at": "2026-11-27T12:00:00Z"
}
```

Reward:

```text
+1 if human_confirmed is true
-1 if human_confirmed is false
```

## 6. Archive claim → appeal score

Input for `src.score_archive.score_archive_claim()`:

```json
{
  "claim_id": "0b61b4d0-c822-4e02-ab4e-cbe740ea9e45",
  "claim_submission_date": "2023-12-05",
  "payer_type": "Commercial_HMO",
  "provider_specialty": "Pulmonology",
  "place_of_service_code": 2,
  "place_of_service_desc": "Telehealth",
  "cpt_code": "94010",
  "modifier": "GT",
  "primary_icd10_dx": "I10",
  "secondary_dx_count": 0,
  "prior_auth_required": true,
  "prior_auth_obtained": true,
  "documentation_completeness": 0.37,
  "claim_amount_usd": 146.02,
  "denial_category": "coding_error",
  "denial_reason_code": "CO-97"
}
```

Output:

```json
{
  "claim_id": "0b61b4d0-c822-4e02-ab4e-cbe740ea9e45",
  "risk_score": 0.9996,
  "model": "xgboost_archive",
  "semantics": "P(successful appeal | denied claim)",
  "flagged": true
}
```

Optional explanation:

```json
{
  "denial_category": "coding_error",
  "recommended_action": "escalate_to_appeal"
}
```
