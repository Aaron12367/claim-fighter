from __future__ import annotations

import json
import unittest

from src.config import load_config
from src.utils import project_path


class TestArchiveScoring(unittest.TestCase):
    def test_sample_claim_scores_with_expected_contract(self) -> None:
        config = load_config()
        model_dir = project_path(config["archive"]["model_dir"])
        if not (model_dir / "model_comparison.json").exists():
            self.skipTest("Run python3 -m src.train_archive first.")

        from src.score_archive import score_archive_claim

        claim_path = project_path("data", "archive", "sample_claim.json")
        with claim_path.open("r", encoding="utf-8") as handle:
            claim = json.load(handle)

        result = score_archive_claim(claim)
        self.assertEqual(
            set(result),
            {"claim_id", "risk_score", "model", "semantics", "flagged"},
        )
        self.assertGreaterEqual(result["risk_score"], 0.0)
        self.assertLessEqual(result["risk_score"], 1.0)
        self.assertIsInstance(result["flagged"], bool)
        self.assertEqual(result["model"], "xgboost_archive")


if __name__ == "__main__":
    unittest.main()
