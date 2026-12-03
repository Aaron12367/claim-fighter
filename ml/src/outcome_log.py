"""Human-outcome logging and the +1/-1 RL reward concept.

No live learning is implemented. This file only records feedback for later use.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any, Mapping

from .config import load_config
from .utils import now_iso, project_path

FIELDS = [
    "claim_id",
    "model_decision",
    "risk_score",
    "human_confirmed",
    "reward",
    "resolved_at",
]


def _coerce_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    return str(value or "").strip().lower() in {"1", "true", "yes", "y", "t"}


def _log_path() -> Path:
    config = load_config()
    return project_path(config["paths"]["logs"], "outcomes.csv")


def _default_decision(risk_score: float | None) -> str:
    config = load_config()
    threshold = float(config["model"]["flag_threshold"])
    if risk_score is None:
        return "unknown"
    return "flag_for_review" if risk_score >= threshold else "no_flag"


def log_outcome(
    claim_id: str,
    human_confirmed: bool | str | int,
    model_decision: str | None = None,
    risk_score: float | None = None,
    resolved_at: str | None = None,
) -> dict[str, Any]:
    """Append one reviewed outcome and return the logged row."""
    config = load_config()
    confirmed = _coerce_bool(human_confirmed)
    decision = model_decision or _default_decision(risk_score)
    reward = int(
        config["rl"]["positive_reward"]
        if confirmed
        else config["rl"]["negative_reward"]
    )

    row: dict[str, Any] = {
        "claim_id": str(claim_id),
        "model_decision": decision,
        "risk_score": "" if risk_score is None else round(float(risk_score), 4),
        "human_confirmed": confirmed,
        "reward": reward,
        "resolved_at": resolved_at or now_iso(),
    }

    path = _log_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists() or path.stat().st_size == 0

    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerow(
            {
                **row,
                "human_confirmed": str(row["human_confirmed"]).lower(),
            }
        )

    return row


def load_outcomes() -> list[dict[str, Any]]:
    path = _log_path()
    if not path.exists():
        return []

    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)

    for row in rows:
        row["human_confirmed"] = _coerce_bool(row.get("human_confirmed"))
        try:
            row["risk_score"] = (
                float(row["risk_score"]) if row.get("risk_score") not in {"", None} else None
            )
        except (TypeError, ValueError):
            row["risk_score"] = None
        try:
            row["reward"] = int(row["reward"])
        except (TypeError, ValueError, KeyError):
            row["reward"] = 0
    return rows


def outcome_summary() -> dict[str, Any]:
    rows = load_outcomes()
    confirmed = sum(1 for row in rows if row["human_confirmed"])
    rewards = [row["reward"] for row in rows]
    return {
        "total": len(rows),
        "confirmed": confirmed,
        "overturned": len(rows) - confirmed,
        "total_reward": sum(rewards),
        "average_reward": round(sum(rewards) / len(rewards), 4) if rewards else 0.0,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--claim-id")
    parser.add_argument("--decision", default=None)
    parser.add_argument("--risk-score", type=float, default=None)
    parser.add_argument("--confirmed", help="true or false")
    parser.add_argument("--summary", action="store_true", help="Print summary only.")
    args = parser.parse_args(argv)

    if args.summary:
        print(outcome_summary())
        return

    if not args.claim_id or args.confirmed is None:
        parser.error("--claim-id and --confirmed are required unless --summary is used")

    row = log_outcome(
        claim_id=args.claim_id,
        human_confirmed=args.confirmed,
        model_decision=args.decision,
        risk_score=args.risk_score,
    )
    print(row)


if __name__ == "__main__":
    main()
