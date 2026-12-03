from __future__ import annotations

import unittest

import pandas as pd

from src.preprocess import (
    DECISION_DERIVED_COLUMNS,
    MODEL_INPUT_COLUMNS,
    STRICT_MODEL_INPUT_COLUMNS,
    fit_preprocess,
    transform,
)
from src.rules import build_neutral_claim_description
from src.train_structured import FEATURE_SETS


def _sample_frame() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "age": 58,
                "policy_start_date": "2020-01-01",
                "claim_date": "2022-01-01",
                "hospital_bill_amount": 120000.0,
                "total_claim_amount": 100000.0,
                "sum_insured": 500000.0,
                "non_payable_items": 5000.0,
                "room_category": "Private",
                "hospital_tier": "Tier 2",
                "icu_days": 1,
                "length_of_stay": 4,
                "cashless_claim": 1,
                "has_diabetes": 1,
                "has_hypertension": 0,
                "rejection_reason": "waiting_period",
            }
        ]
    )


class TestOmbudsmanFeatureGuards(unittest.TestCase):
    def test_decision_derived_columns_are_excluded(self) -> None:
        self.assertEqual(
            set(DECISION_DERIVED_COLUMNS),
            {"rejection_reason", "diagnosis_code", "waiting_period_violation"},
        )
        for column in DECISION_DERIVED_COLUMNS:
            self.assertNotIn(column, STRICT_MODEL_INPUT_COLUMNS)
            self.assertIn(column, MODEL_INPUT_COLUMNS)

    def test_legacy_feature_set_is_explicit_opt_in(self) -> None:
        strict_columns, strict_name = FEATURE_SETS["strict"]
        legacy_columns, legacy_name = FEATURE_SETS["legacy"]
        self.assertEqual(strict_name, "strict_facts_only")
        self.assertEqual(legacy_name, "legacy_includes_decision_fields")
        for column in DECISION_DERIVED_COLUMNS:
            self.assertNotIn(column, strict_columns)
            self.assertIn(column, legacy_columns)

    def test_preprocessing_fits_only_strict_columns(self) -> None:
        stats = fit_preprocess(
            _sample_frame(),
            feature_columns=STRICT_MODEL_INPUT_COLUMNS,
        )
        self.assertEqual(stats["feature_columns"], STRICT_MODEL_INPUT_COLUMNS)
        self.assertNotIn("rejection_reason", stats["categorical_fill"])
        self.assertNotIn("diagnosis_code", stats["categorical_fill"])
        self.assertNotIn("waiting_period_violation", stats["numeric_medians"])

    def test_transform_emits_no_decision_columns(self) -> None:
        stats = fit_preprocess(
            _sample_frame(),
            feature_columns=STRICT_MODEL_INPUT_COLUMNS,
        )
        encoded = transform(_sample_frame(), stats)
        forbidden = ("rejection_reason_", "diagnosis_code_", "waiting_period_violation")
        for column in encoded.columns:
            for prefix in forbidden:
                self.assertFalse(
                    column == prefix or column.startswith(prefix),
                    msg=f"Decision-derived column leaked: {column}",
                )

    def test_neutral_text_has_no_decision_wording(self) -> None:
        frame = _sample_frame()
        frame["policy_tenure_months"] = 24
        text = build_neutral_claim_description(frame.iloc[0]).lower()
        for word in ("reject", "rejection", "waiting period", "pre-existing"):
            self.assertNotIn(word, text)
        self.assertIn("policy tenure was 24 months", text)


if __name__ == "__main__":
    unittest.main()
