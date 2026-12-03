from __future__ import annotations

import math
import unittest
from pathlib import Path

from src.config import load_config
from src.preprocess import claim_to_dataframe, parse_currency
from src.rules import normalize_reason
from src.utils import project_path


class TestHelpers(unittest.TestCase):
    def test_parse_currency_variants(self) -> None:
        self.assertEqual(parse_currency("₹151,678"), 151678.0)
        self.assertEqual(parse_currency("151,678.00"), 151678.0)
        self.assertEqual(parse_currency(151678.0), 151678.0)
        self.assertTrue(math.isnan(parse_currency("")))

    def test_normalize_reason(self) -> None:
        self.assertEqual(normalize_reason("Waiting Period"), "waiting_period")
        self.assertEqual(normalize_reason("room rent"), "room_rent_upgrade")
        self.assertEqual(normalize_reason("unknown text"), "insufficient_documentation")

    def test_claim_to_dataframe_contract(self) -> None:
        frame = claim_to_dataframe(
            {
                "claim_id": "CLM-TEST",
                "amount": "₹100,000",
                "hospital_type": "tier_1",
                "policy_tenure_months": 30,
                "rejection_reason": "pre_existing_condition",
            }
        )
        self.assertEqual(len(frame), 1)
        self.assertEqual(frame.iloc[0]["total_claim_amount"], 100000.0)
        self.assertEqual(frame.iloc[0]["hospital_tier"], "Tier 1")
        self.assertEqual(frame.iloc[0]["rejection_reason"], "pre_existing_condition")


class TestScoring(unittest.TestCase):
    def test_score_claim_shape_when_artifacts_exist(self) -> None:
        config = load_config()
        comparison = project_path(config["paths"]["models"], "model_comparison.json")
        if not comparison.exists():
            self.skipTest("Run python3 -m src.run_pipeline first.")

        from src.score import score_claim

        claim_path = project_path("data", "sample_claim.json")
        import json

        with Path(claim_path).open("r", encoding="utf-8") as handle:
            claim = json.load(handle)

        result = score_claim(claim)
        self.assertEqual(
            set(result),
            {"claim_id", "risk_score", "model", "semantics", "flagged"},
        )
        self.assertGreaterEqual(result["risk_score"], 0.0)
        self.assertLessEqual(result["risk_score"], 1.0)
        self.assertIsInstance(result["flagged"], bool)


if __name__ == "__main__":
    unittest.main()
