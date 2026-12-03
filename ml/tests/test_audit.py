from __future__ import annotations

import unittest

import pandas as pd

from src.audit_claim_status import (
    ALWAYS_EXCLUDE,
    STRICT_CATEGORICAL,
    STRICT_NUMERIC,
    build_target,
    engineer_features,
)


class TestAuditPipelineGuards(unittest.TestCase):
    def test_leakage_columns_are_not_features(self) -> None:
        leakage = {
            "claim_status",
            "approval_status",
            "claim_decision",
            "rejection_reason",
            "denial_reason",
            "label_source",
            "is_synthetic_label",
            "synthetic_rejection_probability",
        }
        self.assertTrue(leakage.issubset(set(ALWAYS_EXCLUDE)))
        for column in leakage:
            self.assertNotIn(column, STRICT_NUMERIC)
            self.assertNotIn(column, STRICT_CATEGORICAL)

    def test_target_direction(self) -> None:
        frame = pd.DataFrame(
            {"claim_status": ["approved", "rejected", "APPROVED", " rejected "]}
        )
        self.assertEqual(build_target(frame).tolist(), [1, 0, 1, 0])

    def test_tenure_is_derived_from_dates(self) -> None:
        frame = pd.DataFrame(
            {
                "policy_start_date": ["2020-01-01"],
                "claim_date": ["2022-01-01"],
                "has_diabetes": [0],
                "has_hypertension": [0],
                "family_history_cardiac": [0],
                "hospital_bill_amount": [1000.0],
                "sum_insured": [100000.0],
                "total_claim_amount": [800.0],
                "non_payable_items": [50.0],
                "icu_days": [1],
                "length_of_stay": [3],
                "room_category": ["private"],
            }
        )
        engineered = engineer_features(frame)
        self.assertEqual(float(engineered.loc[0, "policy_tenure_months"]), 24.0)
        self.assertAlmostEqual(float(engineered.loc[0, "bill_to_sum_ratio"]), 0.01)
        self.assertAlmostEqual(float(engineered.loc[0, "claim_to_sum_ratio"]), 0.008)


if __name__ == "__main__":
    unittest.main()
