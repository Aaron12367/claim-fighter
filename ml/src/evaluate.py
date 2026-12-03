"""Compare all models and select the main risk scorer."""

from __future__ import annotations

import argparse

from .config import load_config
from .utils import load_json, now_iso, project_path, save_json


def _safe_float(value: object) -> float:
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return -1.0


def main(argv: list[str] | None = None) -> None:
    config = load_config()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models-dir",
        default=config["paths"]["models"],
        help="Directory containing metrics_*.json files.",
    )
    args = parser.parse_args(argv)

    model_dir = project_path(args.models_dir)
    sources = [
        ("nb_text", "metrics_text.json"),
        ("decision_tree", "metrics_decision_tree.json"),
        ("xgboost", "metrics_xgboost.json"),
    ]

    candidates: list[dict] = []
    for name, filename in sources:
        path = model_dir / filename
        if not path.exists():
            continue
        metrics = load_json(path)
        candidates.append(
            {
                "name": name,
                "accuracy": _safe_float(metrics.get("accuracy")),
                "precision": _safe_float(metrics.get("precision")),
                "recall": _safe_float(metrics.get("recall")),
                "f1": _safe_float(metrics.get("f1")),
                "roc_auc": _safe_float(metrics.get("roc_auc")),
            }
        )

    if not candidates:
        raise FileNotFoundError(
            f"No metrics found in {model_dir}. Train the models first."
        )

    ranking = sorted(
        candidates,
        key=lambda item: (item["f1"], item["roc_auc"]),
        reverse=True,
    )
    best = ranking[0]

    preferred_name = str(config["model"]["preferred_risk_model"])
    tolerance = float(config["model"]["preferred_tolerance"])
    preferred = next((item for item in candidates if item["name"] == preferred_name), None)

    if preferred and (best["f1"] - preferred["f1"]) <= tolerance:
        selected = preferred["name"]
        selection_reason = (
            f"Preferred model '{preferred_name}' is within "
            f"{tolerance:.3f} F1 of the best model."
        )
    else:
        selected = best["name"]
        selection_reason = f"Best F1 model '{best['name']}' selected."

    comparison = {
        "generated_at": now_iso(),
        "selection_reason": selection_reason,
        "best_by_f1": best["name"],
        "selected_as_risk_scorer": selected,
        "retained_quick_filter": (
            "nb_text" if any(item["name"] == "nb_text" for item in candidates) else None
        ),
        "semantics": "P(ombudsman overturns rejection)",
        "threshold": float(config["model"]["flag_threshold"]),
        "warning": (
            "Synthetic rule-proxy labels, not verified IRDAI decisions. "
            "The default pipeline is facts-only and splits before preprocessing. "
            "Do not treat these metrics as real-world ombudsman accuracy."
        ),
        "ranking": ranking,
        "candidates": candidates,
    }
    save_json(model_dir / "model_comparison.json", comparison)

    print("Model comparison:")
    for item in ranking:
        auc = item["roc_auc"]
        auc_text = "n/a" if auc < 0 else f"{auc:.3f}"
        print(
            f"  {item['name']:<14} "
            f"accuracy={item['accuracy']:.3f} "
            f"f1={item['f1']:.3f} "
            f"roc_auc={auc_text}"
        )
    print(f"Selected risk scorer: {selected}")
    print(f"Reason: {selection_reason}")


if __name__ == "__main__":
    main()
