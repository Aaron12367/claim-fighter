"""Convert the labeled Kaggle-style CSV into the internal training schema.

Two label modes:

``claim_status``
    Honest mode. Uses the supplied claim status as the label:
    approved -> overturned, rejected -> upheld. The supplied labels carry
    very weak signal, so accuracy is around the majority baseline.

``irdai_proxy``
    Demo mode. Ignores the supplied claim status and relabels every row with
    the IRDAI-style rule engine in ``rules.py``. This produces a learnable
    synthetic target and high accuracy, but it is NOT the supplied ground
    truth. Use only when a demo needs a strong risk model. The resulting
    ~97.6% accuracy is rule reproduction; see ``docs/audit_report.md``.
"""

from __future__ import annotations

import argparse
import random
from typing import Any, Mapping

import pandas as pd

from .config import load_config
from .rules import (
    build_claim_description,
    build_neutral_claim_description,
    clean_category,
    diagnosis_for,
    is_upgrade_room,
    months_between,
    normalize_hospital_tier,
)
from .utils import ensure_dir, project_path

LABEL_MAP = {
    "approved": "overturned",
    "rejected": "upheld",
}

PROXY_OVERTURN_REASONS = {
    "room_rent_upgrade",
    "insufficient_documentation",
}

LEAKAGE_COLUMNS = (
    "claim_status",
    "approval_status",
    "claim_decision",
    "synthetic_rejection_probability",
    "label_source",
    "is_synthetic_label",
)


def _first_nonempty(row: Mapping[str, Any], names: list[str], default: str = "") -> str:
    for name in names:
        value = row.get(name)
        if value is None:
            continue
        try:
            if pd.isna(value):
                continue
        except TypeError:
            pass
        text = str(value).strip()
        if text:
            return text
    return default


def _number(value: Any, default: float = 0.0) -> float:
    try:
        if pd.isna(value):
            return float(default)
    except TypeError:
        pass
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def _yes_no(value: Any) -> int:
    return 1 if clean_category(value) in {"yes", "true", "1", "y"} else 0


def _rule_row(row: Mapping[str, Any], tenure: int) -> dict[str, Any]:
    return {
        "policy_tenure_months": tenure,
        "age": _number(row.get("age"), 45),
        "total_claim_amount": _number(row.get("total_claim_amount")),
        "sum_insured": _number(row.get("sum_insured")),
        "hospital_bill_amount": _number(row.get("hospital_bill_amount")),
        "non_payable_items": _number(row.get("non_payable_items")),
        "hospital_tier": row.get("hospital_tier"),
        "room_category": row.get("room_category"),
        "icu_days": _number(row.get("icu_days")),
        "length_of_stay": _number(row.get("length_of_stay")),
        "cashless_claim": _yes_no(row.get("cashless_claim")),
        "has_diabetes": _number(row.get("has_diabetes")),
        "has_hypertension": _number(row.get("has_hypertension")),
        "family_history_cardiac": _number(row.get("family_history_cardiac")),
        "past_claims_count": 0,
    }


def _proxy_reason(rule_row: Mapping[str, Any]) -> str:
    """Derive a rejection reason from features, never from the supplied label."""
    tenure = float(rule_row["policy_tenure_months"])
    if tenure < 12:
        return "waiting_period"

    pre_existing = any(
        float(rule_row.get(field, 0)) > 0
        for field in ("has_diabetes", "has_hypertension", "family_history_cardiac")
    )
    if pre_existing and tenure < 24:
        return "pre_existing_condition"

    bill = float(rule_row.get("hospital_bill_amount", 0))
    non_payable = float(rule_row.get("non_payable_items", 0))
    if bill > 0 and (non_payable / bill) > 0.15:
        return "non_payable_items"

    if is_upgrade_room(rule_row.get("room_category")):
        return "room_rent_upgrade"

    if int(rule_row.get("cashless_claim", 0)) == 1:
        return "insufficient_documentation"

    total = float(rule_row.get("total_claim_amount", 0))
    sum_insured = float(rule_row.get("sum_insured", 0))
    if sum_insured > 0 and (total / sum_insured) > 1.0:
        return "claim_amount_exceeds_sum_insured"

    return "insufficient_documentation"


def prepare_frame(
    frame: pd.DataFrame,
    label_source: str = "claim_status",
    seed: int = 42,
) -> pd.DataFrame:
    if label_source not in {"claim_status", "irdai_proxy"}:
        raise ValueError(f"Unknown label_source: {label_source}")

    prepared: list[dict[str, Any]] = []

    for index, row in frame.iterrows():
        status = clean_category(
            _first_nonempty(
                row,
                ["claim_status", "approval_status", "claim_decision"],
            )
        )
        source_reason = _first_nonempty(
            row,
            ["rejection_reason", "denial_reason"],
            "not_recorded",
        )
        tenure = months_between(
            row.get("policy_start_date"),
            row.get("claim_date"),
        )
        rule_row = _rule_row(row, tenure)
        diabetes = float(rule_row["has_diabetes"])
        hypertension = float(rule_row["has_hypertension"])

        if label_source == "claim_status":
            ruling = LABEL_MAP.get(status)
            if ruling is None:
                raise ValueError(
                    f"Row {index} has unknown claim_status={status!r}. "
                    "Expected 'approved' or 'rejected'."
                )
            reason = "unknown"
            description = build_neutral_claim_description(rule_row)
            if diabetes:
                diagnosis = "E11"
            elif hypertension:
                diagnosis = "I10"
            else:
                diagnosis = "Z00"
            proxy_source = "claim_status_approved_as_overturned_proxy"
        else:
            reason = _proxy_reason(rule_row)
            rule_row["rejection_reason"] = reason
            ruling = (
                "overturned"
                if reason in PROXY_OVERTURN_REASONS
                else "upheld"
            )
            # Keep a small amount of label noise so the task is not perfectly
            # deterministic, while still allowing a strong learnable signal.
            if random.Random(seed + index).random() < 0.02:
                ruling = "upheld" if ruling == "overturned" else "overturned"
            description = build_claim_description(rule_row)
            diagnosis = diagnosis_for(reason, diabetes, hypertension)
            proxy_source = "irdai_rule_proxy"

        output = row.to_dict()
        output.update(
            {
                "claim_id": f"CLM-{index + 1:05d}",
                "source_rejection_reason": source_reason,
                "rejection_reason": reason,
                "denial_reason": "",
                "insurer_decision": "rejected",
                "claim_description": description,
                "diagnosis_code": diagnosis,
                "past_claims_count": 0,
                "hospital_type": normalize_hospital_tier(row.get("hospital_tier")),
                "policy_tenure_months": tenure,
                "ombudsman_ruling": ruling,
                "risk_proxy_label_source": proxy_source,
            }
        )
        for leak_column in LEAKAGE_COLUMNS:
            output.pop(leak_column, None)
        prepared.append(output)

    return pd.DataFrame(prepared)


def main(argv: list[str] | None = None) -> None:
    config = load_config()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        default=config["data"]["external_csv"],
        help="Raw labeled CSV path, relative to the ml_rl root.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Prepared training CSV path.",
    )
    parser.add_argument(
        "--label-source",
        choices=["claim_status", "irdai_proxy"],
        default="claim_status",
        help="Use supplied status labels or IRDAI rule-proxy labels.",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    if args.output is None:
        if args.label_source == "claim_status":
            args.output = config["data"]["external_labeled_csv"]
        else:
            args.output = "data/external/claims_proxy_labeled.csv"

    input_path = project_path(args.input)
    if not input_path.exists():
        raise FileNotFoundError(f"Input CSV not found: {input_path}")

    frame = pd.read_csv(input_path)
    prepared = prepare_frame(
        frame,
        label_source=args.label_source,
        seed=args.seed,
    )

    output_path = project_path(args.output)
    ensure_dir(output_path.parent)
    prepared.to_csv(output_path, index=False)

    counts = prepared["ombudsman_ruling"].value_counts().to_dict()
    print(f"Wrote {len(prepared)} prepared rows to {output_path}")
    print(f"Label source: {args.label_source}")
    print(f"Label distribution: {counts}")
    if args.label_source == "irdai_proxy":
        print("WARNING: this relabels the data with IRDAI heuristics, not supplied ground truth.")


if __name__ == "__main__":
    main()
