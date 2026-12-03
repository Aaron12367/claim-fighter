# RL / Feedback Design — Concept Only

This block does **not** learn online. It records human-confirmed outcomes so a later version can train a policy.

## Current behavior

1. `score_claim()` returns a risk score and flag.
2. A human reviews the claim and the system calls `log_outcome()`.
3. The reward is written to `logs/outcomes.csv`.

## Reward definition

```text
+1  human confirms the model decision
-1  human overturns the model decision
```

Examples:

| Model decision | Human result | Reward |
| --- | --- | --- |
| `flag_for_review` | agreed the rejection should be escalated | `+1` |
| `flag_for_review` | said the rejection should stand | `-1` |
| `no_flag` | agreed the rejection should stand | `+1` |
| `no_flag` | escalated it anyway | `-1` |

## Log schema

```text
claim_id, model_decision, risk_score, human_confirmed, reward, resolved_at
```

## Why no live learning yet

- Human outcomes arrive late and are sparse.
- Label quality depends on real ombudsman rulings.
- A wrong online update could degrade the workflow before review.
- The current priority is traceability and metric collection.

## Future extension

Once enough logged outcomes exist:

1. Treat `flagged` as a binary action.
2. Use the reward log as a contextual bandit feedback set.
3. Compare bandit threshold tuning against the fixed threshold in `config/config.json`.
4. Only promote a new policy after offline evaluation on held-out human-confirmed cases.
