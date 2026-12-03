"""Generate a synthetic Kaggle-like claims CSV with simulated ombudsman labels.

Uses only the Python standard library so it can run before requirements are installed.
"""

from __future__ import annotations

import argparse
import csv
import random
from collections import Counter
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from .config import load_config
from .rules import (
    build_claim_description,
    derive_ombudsman_ruling,
    diagnosis_for,
    months_between,
)
from .utils import ensure_dir, project_path

REFERENCE_DATE = date(2026, 11, 27)

STATES = ["Maharashtra", "Karnataka", "Delhi", "Tamil Nadu", "Gujarat", "West Bengal"]
CITIES_BY_STATE = {
    "Maharashtra": ["Mumbai", "Pune", "Nagpur"],
    "Karnataka": ["Bengaluru", "Mysuru", "Hubballi"],
    "Delhi": ["New Delhi", "Gurugram", "Noida"],
    "Tamil Nadu": ["Chennai", "Coimbatore", "Madurai"],
    "Gujarat": ["Ahmedabad", "Surat", "Vadodara"],
    "West Bengal": ["Kolkata", "Howrah", "Darjeeling"],
}
GENDER_CHOICES = [
    ("F", 0.18),
    ("Female", 0.18),
    ("female", 0.10),
    ("M", 0.20),
    ("Male", 0.22),
    ("male", 0.12),
]
OCCUPATIONS = ["salaried", "self_employed", "business", "retired", "homemaker"]
POLICY_TYPES = ["individual", "family_floater", "senior_citizen"]
HOSPITAL_PREFIXES = ["City", "Sterling", "Apollo", "Greenfield", "Royal", "Lifeline"]
HOSPITAL_SUFFIXES = ["Hospital", "Medical Centre", "Institute", "Clinic"]
REASON_WEIGHTS = [
    ("waiting_period", 0.18),
    ("pre_existing_condition", 0.17),
    ("non_payable_items", 0.16),
    ("room_rent_upgrade", 0.15),
    ("insufficient_documentation", 0.17),
    ("claim_amount_exceeds_sum_insured", 0.17),
]
TIER_WEIGHTS = [("Tier 1", 0.28), ("Tier 2", 0.47), ("Tier 3", 0.25)]
ROOM_WEIGHTS = [
    ("General Ward", 0.30),
    ("Standard", 0.27),
    ("Shared", 0.15),
    ("Deluxe", 0.15),
    ("Super Deluxe", 0.08),
    ("Private", 0.05),
]

HEADER = [
    "claim_id",
    "policy_id",
    "customer_name",
    "gender",
    "age",
    "marital_status",
    "state",
    "city",
    "pincode",
    "aadhaar_masked",
    "occupation_type",
    "annual_income_inr",
    "bmi",
    "tobacco_usage",
    "alcohol_units_per_week",
    "physical_activity_level",
    "diet_type",
    "has_diabetes",
    "has_hypertension",
    "family_history_cardiac",
    "stress_level_score",
    "policy_type",
    "sum_insured",
    "policy_start_date",
    "claim_date",
    "hospital_name",
    "hospital_tier",
    "room_category",
    "icu_days",
    "length_of_stay",
    "cashless_claim",
    "agent_channel",
    "hospital_bill_amount",
    "pre_hospitalization_expense",
    "post_hospitalization_expense",
    "non_payable_items",
    "deductible_amount",
    "co_pay_amount",
    "total_claim_amount",
    "rejection_reason",
    "insurer_decision",
    "claim_description",
    "diagnosis_code",
    "past_claims_count",
    "ombudsman_ruling",
]


def weighted_choice(rng: random.Random, choices: list[tuple[Any, float]]) -> Any:
    total = sum(weight for _, weight in choices)
    draw = rng.random() * total
    running = 0.0
    for value, weight in choices:
        running += weight
        if draw <= running:
            return value
    return choices[-1][0]


def format_amount(value: float, index: int) -> str | float:
    if index % 3 == 0:
        return f"₹{value:,.0f}"
    if index % 3 == 1:
        return round(float(value), 2)
    return f"{value:,.2f}"


def generate_rows(rows: int, seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    generated: list[dict[str, Any]] = []

    for index in range(rows):
        reason = weighted_choice(rng, REASON_WEIGHTS)

        start_year = rng.randint(2019, 2025)
        start = date(start_year, rng.randint(1, 12), rng.randint(1, 28))
        claim = start + timedelta(days=rng.randint(120, 1500))
        if claim > REFERENCE_DATE:
            claim = REFERENCE_DATE - timedelta(days=rng.randint(0, 300))
        if claim <= start:
            claim = start + timedelta(days=120)

        if reason == "waiting_period" and rng.random() < 0.70:
            claim = start + timedelta(days=rng.randint(30, 330))
            if claim > REFERENCE_DATE:
                claim = REFERENCE_DATE

        tenure = months_between(start, claim)

        age = rng.randint(22, 72)
        gender = weighted_choice(rng, GENDER_CHOICES)
        state = rng.choice(STATES)
        city = rng.choice(CITIES_BY_STATE[state])
        bmi = round(rng.uniform(18.0, 36.0), 1)
        has_diabetes = int(rng.random() < (0.08 + max(0, age - 45) * 0.006))
        has_hypertension = int(rng.random() < (0.12 + max(0, age - 42) * 0.007))
        family_history = int(rng.random() < 0.24)
        past_claims = min(6, int(rng.expovariate(1.0 / 1.2)))

        sum_insured = rng.choice([200000, 300000, 500000, 750000, 1000000, 1500000])
        bill = int(round(sum_insured * rng.uniform(0.08, 0.60)))

        if reason == "claim_amount_exceeds_sum_insured":
            bill = int(round(sum_insured * rng.uniform(1.05, 1.45)))
            non_payable = int(round(bill * rng.uniform(0.0, 0.08)))
        elif reason == "non_payable_items":
            non_payable = int(round(bill * rng.uniform(0.22, 0.38)))
        else:
            non_payable = int(round(bill * rng.uniform(0.0, 0.18)))

        pre_expense = int(round(bill * rng.uniform(0.0, 0.08)))
        post_expense = int(round(bill * rng.uniform(0.0, 0.06)))
        deductible = rng.choice([5000, 10000, 15000, 25000])
        co_pay = int(round(bill * rng.uniform(0.0, 0.10)))
        total = max(
            0,
            bill + pre_expense + post_expense - non_payable - deductible - co_pay,
        )

        if reason == "room_rent_upgrade":
            room_category = rng.choice(["Deluxe", "Super Deluxe", "Private"])
        else:
            room_category = weighted_choice(rng, ROOM_WEIGHTS)

        severe = reason in {
            "claim_amount_exceeds_sum_insured",
            "room_rent_upgrade",
        } or rng.random() < 0.35
        icu_days = rng.randint(1, 5) if severe and rng.random() < 0.65 else 0
        length_of_stay = rng.randint(4, 14) if severe else rng.randint(1, 6)
        cashless = int(rng.random() < 0.65)
        hospital_tier = weighted_choice(rng, TIER_WEIGHTS)

        rule_row = {
            "rejection_reason": reason,
            "policy_tenure_months": tenure,
            "age": age,
            "total_claim_amount": total,
            "sum_insured": sum_insured,
            "hospital_bill_amount": bill,
            "non_payable_items": non_payable,
            "hospital_tier": hospital_tier,
            "room_category": room_category,
            "icu_days": icu_days,
            "length_of_stay": length_of_stay,
            "cashless_claim": cashless,
            "has_diabetes": has_diabetes,
            "has_hypertension": has_hypertension,
            "family_history_cardiac": family_history,
            "past_claims_count": past_claims,
        }
        ruling = derive_ombudsman_ruling(rule_row, noise=0.04, rng=rng)

        if index == 7:
            aadhaar = f"{rng.randint(1000, 9999)}-{rng.randint(1000, 9999)}-{rng.randint(1000, 9999)}"
        else:
            aadhaar = f"XXXX-XXXX-{rng.randint(1000, 9999)}"

        row = {
            "claim_id": f"CLM-{index + 1:04d}",
            "policy_id": f"POL-{100000 + index}",
            "customer_name": f"Customer {index + 1:04d}",
            "gender": gender,
            "age": age,
            "marital_status": rng.choice(["married", "single", "divorced", "widowed"]),
            "state": state,
            "city": city,
            "pincode": rng.randint(110001, 855117),
            "aadhaar_masked": aadhaar,
            "occupation_type": rng.choice(OCCUPATIONS),
            "annual_income_inr": rng.choice(
                [250000, 400000, 600000, 900000, 1200000, 1800000]
            ),
            "bmi": bmi,
            "tobacco_usage": rng.choice(["never", "former", "current"]),
            "alcohol_units_per_week": rng.randint(0, 14),
            "physical_activity_level": rng.choice(["low", "moderate", "high"]),
            "diet_type": rng.choice(["vegetarian", "non_vegetarian", "mixed"]),
            "has_diabetes": has_diabetes,
            "has_hypertension": has_hypertension,
            "family_history_cardiac": family_history,
            "stress_level_score": ""
            if rng.random() < 0.08
            else rng.randint(1, 10),
            "policy_type": rng.choice(POLICY_TYPES),
            "sum_insured": sum_insured,
            "policy_start_date": start.isoformat(),
            "claim_date": claim.isoformat(),
            "hospital_name": (
                f"{rng.choice(HOSPITAL_PREFIXES)} {rng.choice(HOSPITAL_SUFFIXES)}"
            ),
            "hospital_tier": hospital_tier,
            "room_category": room_category,
            "icu_days": icu_days,
            "length_of_stay": length_of_stay,
            "cashless_claim": cashless,
            "agent_channel": rng.choice(["direct", "agent", "broker", "online"]),
            "hospital_bill_amount": bill,
            "pre_hospitalization_expense": pre_expense,
            "post_hospitalization_expense": post_expense,
            "non_payable_items": non_payable,
            "deductible_amount": deductible,
            "co_pay_amount": co_pay,
            "total_claim_amount": format_amount(total, index),
            "rejection_reason": reason,
            "insurer_decision": "rejected",
            "claim_description": build_claim_description(rule_row),
            "diagnosis_code": diagnosis_for(
                reason,
                has_diabetes,
                has_hypertension,
            ),
            "past_claims_count": past_claims,
            "ombudsman_ruling": ruling,
        }
        generated.append(row)

    return generated


def main(argv: list[str] | None = None) -> None:
    config = load_config()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rows",
        type=int,
        default=int(config["data"]["default_rows"]),
        help="Number of synthetic claims to generate.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=int(config["data"]["seed"]),
        help="Random seed for reproducibility.",
    )
    parser.add_argument(
        "--out",
        default=config["data"]["raw_csv"],
        help="Output CSV path, relative to the ml_rl root.",
    )
    args = parser.parse_args(argv)

    out_path = project_path(args.out)
    ensure_dir(out_path.parent)

    rows = generate_rows(args.rows, args.seed)
    with out_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=HEADER)
        writer.writeheader()
        writer.writerows(rows)

    counts = Counter(row["ombudsman_ruling"] for row in rows)
    print(f"Wrote {len(rows)} rows to {out_path}")
    print(
        "Label distribution: "
        f"upheld={counts['upheld']}, overturned={counts['overturned']}"
    )


if __name__ == "__main__":
    main()
