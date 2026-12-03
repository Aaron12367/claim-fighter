"""Score a denied claim for appeal success using the archive model."""

from __future__ import annotations

import argparse
import json
from typing import Any, Mapping

import joblib

from .archive_features import build_single_feature_frame, load_payer_rules
from .config import load_config
from .utils import load_json, project_path

SEMANTICS = "P(successful appeal | denied claim)"

ARTIFACT_BY_MODEL = {
    "xgboost_archive": "xgboost_archive.joblib",
    "decision_tree_archive": "decision_tree_archive.joblib",
}

_CACHE: dict[str, Any] = {}


def _load_artifacts() -> dict[str, Any]:
    if _CACHE:
        return _CACHE

    config = load_config()["archive"]
    model_dir = project_path(config["model_dir"])
    comparison_path = model_dir / "model_comparison.json"
    if not comparison_path.exists():
        raise RuntimeError(
            "No archive model found. Run: python3 -m src.train_archive"
        )

    comparison = load_json(comparison_path)
    selected = str(comparison["selected_model"])
    artifact = ARTIFACT_BY_MODEL.get(selected)
    if artifact is None:
        raise RuntimeError(f"Unknown archive model: {selected}")

    _CACHE["selected"] = selected
    _CACHE["model"] = joblib.load(model_dir / artifact)
    _CACHE["threshold"] = float(comparison["selected_threshold"])
    _CACHE["semantics"] = str(comparison.get("semantics", SEMANTICS))
    _CACHE["feature_columns"] = load_json(model_dir / "feature_columns.json")
    _CACHE["numeric_defaults"] = load_json(model_dir / "numeric_defaults.json")
    _CACHE["payer_rules"] = load_payer_rules()
    return _CACHE


def _positive_class_index(model: Any) -> int:
    classes = list(getattr(model, "classes_", [0, 1]))
    if 1 in classes:
        return classes.index(1)
    return len(classes) - 1


def score_archive_claim(claim: Mapping[str, Any]) -> dict[str, Any]:
    artifacts = _load_artifacts()
    features = build_single_feature_frame(
        claim,
        feature_columns=artifacts["feature_columns"],
        numeric_defaults=artifacts["numeric_defaults"],
        payer_rules=artifacts["payer_rules"],
    )
    probabilities = artifacts["model"].predict_proba(features)[0]
    probability = float(probabilities[_positive_class_index(artifacts["model"])])
    flagged = probability >= artifacts["threshold"]

    return {
        "claim_id": str(claim.get("claim_id", "unknown")),
        "risk_score": round(probability, 4),
        "model": artifacts["selected"],
        "semantics": artifacts["semantics"],
        "flagged": bool(flagged),
    }


def explain_archive_claim(claim: Mapping[str, Any]) -> dict[str, Any]:
    result = score_archive_claim(claim)
    result["denial_category"] = claim.get("denial_category", "unknown")
    result["recommended_action"] = (
        "escalate_to_appeal" if result["flagged"] else "accept_rejection"
    )
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--claim", required=True, help="Path to a claim JSON file.")
    parser.add_argument("--explain", action="store_true")
    args = parser.parse_args(argv)

    with project_path(args.claim).open("r", encoding="utf-8") as handle:
        claim = json.load(handle)

    output = explain_archive_claim(claim) if args.explain else score_archive_claim(claim)
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
