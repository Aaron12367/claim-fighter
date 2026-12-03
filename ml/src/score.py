"""Reusable claim scoring API used by the rest of the workflow."""

from __future__ import annotations

import argparse
import json
from typing import Any, Mapping

import joblib

from .config import load_config
from .preprocess import (
    align_features,
    claim_to_dataframe,
    claim_to_neutral_text,
    transform,
)
from .utils import load_json, project_path

SEMANTICS = "P(ombudsman overturns rejection)"

ARTIFACT_BY_MODEL = {
    "nb_text": "nb_text.joblib",
    "decision_tree": "decision_tree.joblib",
    "xgboost": "xgboost.joblib",
}

_CACHE: dict[str, Any] = {}


def _load_artifacts() -> dict[str, Any]:
    if _CACHE:
        return _CACHE

    config = load_config()
    model_dir = project_path(config["paths"]["models"])
    comparison_path = model_dir / "model_comparison.json"
    if not comparison_path.exists():
        raise RuntimeError(
            "No trained artifacts found. Run: python3 -m src.run_pipeline"
        )

    comparison = load_json(comparison_path)
    selected = str(comparison.get("selected_as_risk_scorer", "xgboost"))
    artifact = ARTIFACT_BY_MODEL.get(selected)
    if artifact is None:
        raise RuntimeError(f"Unknown selected model: {selected}")

    model_path = model_dir / artifact
    if not model_path.exists():
        raise RuntimeError(f"Missing model artifact: {model_path}")

    _CACHE["selected"] = selected
    _CACHE["model"] = joblib.load(model_path)
    _CACHE["threshold"] = float(
        comparison.get("threshold", config["model"]["flag_threshold"])
    )
    _CACHE["semantics"] = str(comparison.get("semantics", SEMANTICS))

    if selected == "nb_text":
        vectorizer_path = model_dir / "vectorizer.joblib"
        if not vectorizer_path.exists():
            raise RuntimeError(f"Missing vectorizer artifact: {vectorizer_path}")
        _CACHE["vectorizer"] = joblib.load(vectorizer_path)
    else:
        stats_path = model_dir / "preprocess_stats.json"
        columns_path = model_dir / "feature_columns.json"
        if not stats_path.exists() or not columns_path.exists():
            raise RuntimeError(
                "Missing preprocessing artifacts. Retrain with: "
                "python3 -m src.run_pipeline"
            )
        _CACHE["stats"] = load_json(stats_path)
        _CACHE["feature_columns"] = load_json(columns_path)

    return _CACHE


def _positive_class_index(model: Any) -> int:
    classes = list(getattr(model, "classes_", [0, 1]))
    if 1 in classes:
        return classes.index(1)
    if "overturned" in classes:
        return classes.index("overturned")
    return len(classes) - 1


def _probability(model: Any, features: Any) -> float:
    probabilities = model.predict_proba(features)[0]
    return float(probabilities[_positive_class_index(model)])


def score_claim(claim: Mapping[str, Any]) -> dict[str, Any]:
    """Return the shared ML output contract for one submitted claim."""
    artifacts = _load_artifacts()
    selected = artifacts["selected"]

    if selected == "nb_text":
        # Facts-only text, matching the training input. Do not reuse a
        # caller-supplied claim_description, which may contain decision wording.
        text = claim_to_neutral_text(claim)
        features = artifacts["vectorizer"].transform([text])
    else:
        frame = claim_to_dataframe(claim)
        features = transform(frame, artifacts["stats"])
        features = align_features(features, artifacts["feature_columns"])

    probability = _probability(artifacts["model"], features)
    flagged = probability >= artifacts["threshold"]

    return {
        "claim_id": str(claim.get("claim_id", "unknown")),
        "risk_score": round(probability, 4),
        "model": selected,
        "semantics": artifacts["semantics"],
        "flagged": bool(flagged),
    }


def score_claims(claims: list[Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [score_claim(claim) for claim in claims]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--claim", required=True, help="Path to a claim JSON file.")
    args = parser.parse_args(argv)

    with project_path(args.claim).open("r", encoding="utf-8") as handle:
        claim = json.load(handle)

    print(json.dumps(score_claim(claim), indent=2))


if __name__ == "__main__":
    main()
