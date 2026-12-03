"""Generate the v2 synthetic ombudsman experiment dataset.

This is a separate experiment. It does not overwrite the 400-row demo dataset
or any existing model artifact.

The v2 generator is intentionally more diverse than the v1 generator:

- 3,000 unique claim rows by default (configurable 2,000-5,000).
- Coarse-signature uniqueness prevents exact and near-duplicate records.
- Clinical diagnosis is generated independently of the insurer's rejection
  reason, so it can be used as a legitimate claim detail in Experiment C.
- The insurer's rejection reason is derived from claim facts using a documented
  underwriting rule, not sampled first.
- The ombudsman ruling is generated from a documented reversal score that uses
  the reason plus mitigating facts. The score is thresholded, then flipped with
  a small documented probability to model adjudicator discretion.

Label-rule history:

- ``v2.0_bernoulli`` (pilot, kept in ``claims_pilot_bernoulli.csv``) drew the
  ruling directly from the reversal score. That adds a coin flip to every row
  whose score is near 0.5, so the Bayes-optimal accuracy on the pilot data is
  only about 66%. It is preserved as a high-noise variant, not the primary
  dataset.
- ``v2.1_threshold_flip`` (primary) thresholds the same score at 0.5 and flips
  a small share of rows. This is a learnable rule-proxy with deliberate label
  noise, not a claim that real adjudication is this predictable.

Every row is marked synthetic. The labels are NOT verified IRDAI or Insurance
Ombudsman decisions.
"""

from __future__ import annotations

import argparse
import calendar
import csv
import random
from collections import Counter
from datetime import date, timedelta
from typing import Any, Mapping

from .config import load_config
from .generate_data import weighted_choice
from .utils import ensure_dir, project_path

REFERENCE_DATE = date(2026, 11, 27)
DEFAULT_ROWS = 3000
DATA_VERSION = "v2"
LABEL_SOURCE = "synthetic_ombudsman_v2"
GENERATOR_NAME = "generate_ombudsman_v2"
LABEL_FLIP_RATE = 0.08
LABEL_RULE_VERSION = "v2.1_threshold_flip_0.08"

STATES = ["Maharashtra", "Karnataka", "Delhi", "Tamil Nadu", "Gujarat", "West Bengal"]
CITIES_BY_STATE = {
    "Maharashtra": ["Mumbai", "Pune", "Nagpur"],
    "Karnataka": ["Bengaluru", "Mysuru", "Hubballi"],
    "Delhi": ["New Delhi", "Gurugram", "Noida"],
    "Tamil Nadu": ["Chennai", "Coimbatore", "Madurai"],
    "Gujarat": ["Ahmedabad", "Surat", "Vadodara"],
    "West Bengal": ["Kolkata", "Howrah", "Darjeeling"],
}
OCCUPATIONS = ["salaried", "self_employed", "business", "retired", "homemaker"]
POLICY_TYPES = [("individual", 0.52), ("family_floater", 0.33), ("senior_citizen", 0.15)]
HOSPITAL_PREFIXES = ["City", "Sterling", "Apollo", "Greenfield", "Royal", "Lifeline", "Sunrise"]
HOSPITAL_SUFFIXES = ["Hospital", "Medical Centre", "Institute", "Clinic", "Healthcare"]
TIER_WEIGHTS = [("Tier 1", 0.26), ("Tier 2", 0.48), ("Tier 3", 0.26)]
ROOM_WEIGHTS = [
    ("General Ward", 0.24),
    ("Shared", 0.16),
    ("Standard", 0.20),
    ("Semi-Private", 0.14),
    ("Private", 0.12),
    ("Deluxe", 0.09),
    ("Suite", 0.05),
]
ROOM_RANK = {
    "General Ward": 0,
    "Shared": 1,
    "Standard": 2,
    "Semi-Private": 3,
    "Private": 4,
    "Deluxe": 5,
    "Suite": 6,
}
HIGH_END_ROOMS = {"Private", "Deluxe", "Suite"}

DIAGNOSIS_GROUPS = [
    ("cardiac", ["I10", "I25", "I50"], 0.14),
    ("endocrine", ["E11", "E78", "E03"], 0.15),
    ("orthopedic", ["M17", "M54", "S83"], 0.15),
    ("oncology", ["C50", "C34", "C18"], 0.08),
    ("respiratory", ["J18", "J45", "J44"], 0.12),
    ("gastro", ["K21", "K35", "K57"], 0.12),
    ("renal", ["N18", "N20", "N39"], 0.08),
    ("maternity", ["O80", "O70", "O47"], 0.06),
    ("neuro", ["G40", "G43", "I63"], 0.05),
    ("other", ["R69", "R50", "R07"], 0.05),
]

PRE_EXISTING_GROUPS = {"cardiac", "endocrine", "renal", "oncology"}
REASON_BASE_PROBABILITY = {
    "waiting_period": 0.36,
    "pre_existing_condition": 0.34,
    "non_payable_items": 0.40,
    "room_rent_upgrade": 0.44,
    "insufficient_documentation": 0.38,
    "claim_amount_exceeds_sum_insured": 0.34,
    "policy_exclusion": 0.28,
}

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
    "policy_tenure_months",
    "past_claims_count",
    "waiting_period_months",
    "ped_waiting_period_months",
    "waiting_period_served",
    "ped_waiting_served",
    "waiting_period_applicable",
    "condition_disclosed",
    "room_rent_limit",
    "room_upgrade",
    "room_upgrade_medically_necessary",
    "lower_room_available",
    "is_high_end_room",
    "hospital_name",
    "hospital_tier",
    "hospital_type",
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
    "claim_to_sum_ratio",
    "non_payable_share",
    "severity",
    "pre_existing_proxy",
    "diagnosis_group",
    "diagnosis_code",
    "has_pre_existing_condition",
    "claim_exceeds_sum_insured",
    "documentation_completeness",
    "documentation_status",
    "essential_document_missing",
    "missing_documents_count",
    "policy_rider",
    "rejection_reason",
    "insurer_decision",
    "claim_description",
    "ombudsman_ruling",
    "is_synthetic_label",
    "label_source",
    "data_version",
    "synthetic_generator",
    "label_rule_version",
    "label_flip_rate",
]


def clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def subtract_months(day: date, months: int) -> date:
    year = day.year - (day.month - 1 - months) // 12
    month = (day.month - 1 - months) % 12 + 1
    last_day = calendar.monthrange(year, month)[1]
    return date(year, month, min(day.day, last_day))


def eligible_room(policy_type: str, sum_insured: int) -> str:
    if policy_type == "senior_citizen":
        return "Private"
    if sum_insured < 500_000:
        return "General Ward"
    if sum_insured < 750_000:
        return "Shared"
    if sum_insured < 1_000_000:
        return "Standard"
    if sum_insured < 1_500_000:
        return "Semi-Private"
    return "Private"


def diagnosis_for_group(rng: random.Random, group: str, codes: list[str]) -> str:
    return rng.choice(codes)


def derive_rejection_reason(row: Mapping[str, Any]) -> str:
    """Derive the insurer's stated reason from claim facts.

    This is the insurer's reason, available before ombudsman adjudication. The
    order is deliberate and documented in docs/model_improvement_experiment.md.
    """
    if float(row["documentation_completeness"]) < 0.60:
        return "insufficient_documentation"
    if int(row["policy_tenure_months"]) < int(row["waiting_period_months"]):
        return "waiting_period"
    if bool(row["has_pre_existing_condition"]) and int(
        row["policy_tenure_months"]
    ) < int(row["ped_waiting_period_months"]):
        return "pre_existing_condition"
    if bool(row["claim_exceeds_sum_insured"]):
        return "claim_amount_exceeds_sum_insured"
    if bool(row["room_upgrade"]):
        return "room_rent_upgrade"
    if float(row["non_payable_share"]) > 0.15:
        return "non_payable_items"
    return "policy_exclusion"


def overturn_probability(row: Mapping[str, Any]) -> float:
    """Documented synthetic reversal score for the ombudsman ruling."""
    reason = str(row["rejection_reason"])
    probability = REASON_BASE_PROBABILITY[reason]

    if reason == "waiting_period":
        if not bool(row["waiting_period_applicable"]):
            probability += 0.34
        if bool(row["waiting_period_served"]):
            probability += 0.22
    elif reason == "pre_existing_condition":
        if bool(row["condition_disclosed"]):
            probability += 0.30
        else:
            probability -= 0.14
        if bool(row["ped_waiting_served"]):
            probability += 0.18
    elif reason == "insufficient_documentation":
        if float(row["documentation_completeness"]) >= 0.80:
            probability += 0.28
        if not bool(row["essential_document_missing"]):
            probability += 0.24
        if int(row["missing_documents_count"]) == 0:
            probability += 0.10
    elif reason == "non_payable_items":
        share = float(row["non_payable_share"])
        if share <= 0.20:
            probability += 0.24
        if share >= 0.30:
            probability -= 0.15
    elif reason == "room_rent_upgrade":
        if bool(row["room_upgrade_medically_necessary"]):
            probability += 0.30
        if not bool(row["lower_room_available"]):
            probability += 0.15
    elif reason == "claim_amount_exceeds_sum_insured":
        ratio = float(row["claim_to_sum_ratio"])
        if ratio <= 1.10:
            probability += 0.30
        if ratio >= 1.50:
            probability -= 0.15
    elif reason == "policy_exclusion":
        if bool(row["policy_rider"]):
            probability += 0.35

    if float(row["severity"]) >= 4.0:
        probability += 0.04
    if int(row["past_claims_count"]) >= 4:
        probability -= 0.04
    if bool(row["cashless_claim"]):
        probability += 0.02
    if int(row["age"]) >= 65:
        probability += 0.02
    if float(row["documentation_completeness"]) >= 0.90:
        probability += 0.03

    return clamp(probability, 0.05, 0.95)


def derive_ruling(
    row: Mapping[str, Any],
    rng: random.Random,
    flip_rate: float = LABEL_FLIP_RATE,
) -> str:
    """Threshold the reversal score, then flip a small share of labels.

    ``flip_rate`` is a documented synthetic assumption about adjudicator
    discretion. It is not estimated from real ombudsman decisions.
    """
    score = overturn_probability(row)
    ruling = "overturned" if score >= 0.5 else "upheld"
    if rng.random() < flip_rate:
        ruling = "upheld" if ruling == "overturned" else "overturned"
    return ruling


def build_description(row: Mapping[str, Any]) -> str:
    """Reason-aware description for compatibility; not used by Experiment A."""
    return (
        f"Patient aged {row['age']} was treated at a {row['hospital_tier']} hospital "
        f"in a {row['room_category']} room for {row['length_of_stay']} days, "
        f"including {row['icu_days']} ICU days. The policy had been active for "
        f"{row['policy_tenure_months']} months and the net claim was INR "
        f"{row['total_claim_amount']:,.0f}. The insurer rejected the claim for "
        f"{str(row['rejection_reason']).replace('_', ' ')}."
    )


def signature(row: Mapping[str, Any]) -> tuple[Any, ...]:
    """Coarse near-duplicate key; no two generated rows share one."""
    return (
        int(row["age"]) // 5,
        int(row["policy_tenure_months"]) // 6,
        int(row["sum_insured"]),
        int(float(row["total_claim_amount"]) // 25_000),
        str(row["rejection_reason"]),
        str(row["room_category"]),
        str(row["hospital_tier"]),
        str(row["diagnosis_group"]),
        int(float(row["documentation_completeness"]) * 5),
        min(int(row["past_claims_count"]), 4),
        int(row["cashless_claim"]),
    )


def _generate_candidate(
    rng: random.Random,
    index: int,
    label_flip_rate: float = LABEL_FLIP_RATE,
) -> dict[str, Any]:
    age = int(rng.triangular(18, 80, 44))
    gender = rng.choice(["male", "female"])
    marital_status = rng.choice(["married", "single", "divorced", "widowed"])
    state = rng.choice(STATES)
    city = rng.choice(CITIES_BY_STATE[state])
    bmi = round(rng.uniform(17.5, 38.0), 1)
    diabetes_probability = 0.06 + max(0, age - 40) * 0.008 + max(0, bmi - 25) * 0.004
    hypertension_probability = 0.10 + max(0, age - 38) * 0.009 + max(0, bmi - 24) * 0.003
    has_diabetes = int(rng.random() < clamp(diabetes_probability, 0.03, 0.75))
    has_hypertension = int(rng.random() < clamp(hypertension_probability, 0.05, 0.80))
    family_history = int(rng.random() < 0.22)
    stress_level = "" if rng.random() < 0.06 else rng.randint(1, 10)

    policy_type = weighted_choice(rng, POLICY_TYPES)
    if age < 55 and policy_type == "senior_citizen":
        policy_type = "family_floater" if rng.random() < 0.5 else "individual"

    sum_insured = rng.choice([200_000, 300_000, 500_000, 750_000, 1_000_000, 1_500_000, 2_000_000])
    tenure_months = int(rng.triangular(1, 120, 30))
    claim_date = REFERENCE_DATE - timedelta(days=rng.randint(0, 900))
    policy_start = subtract_months(claim_date, tenure_months)
    past_claims = min(7, int(rng.expovariate(1.0 / 1.4)))

    diagnosis_group = weighted_choice(
        rng, [(item[0], item[2]) for item in DIAGNOSIS_GROUPS]
    )
    diagnosis_codes = next(
        codes for name, codes, _ in DIAGNOSIS_GROUPS if name == diagnosis_group
    )
    diagnosis_code = diagnosis_for_group(rng, diagnosis_group, diagnosis_codes)

    waiting_period_months = rng.choice([12, 12, 12, 24, 24, 36])
    if diagnosis_group == "maternity":
        waiting_period_months = 24
    elif diagnosis_group in {"cardiac", "endocrine", "renal", "oncology"}:
        waiting_period_months = rng.choice([24, 24, 36])

    pre_existing = diagnosis_group in PRE_EXISTING_GROUPS and (
        has_diabetes
        or has_hypertension
        or family_history
        or rng.random() < 0.35
    )
    ped_waiting_period_months = (
        rng.choice([24, 36, 48]) if pre_existing else 0
    )
    waiting_period_served = tenure_months >= waiting_period_months
    ped_waiting_served = pre_existing and tenure_months >= ped_waiting_period_months
    waiting_period_applicable = rng.random() < (
        0.50 if diagnosis_group == "other" else 0.92
    )
    condition_disclosed = (
        rng.random() < 0.70 if pre_existing else True
    )

    room_rent_limit = eligible_room(policy_type, sum_insured)
    room_category = weighted_choice(rng, ROOM_WEIGHTS)
    if rng.random() < 0.32:
        eligible_rank = ROOM_RANK[room_rent_limit]
        upgrade_rooms = [room for room, rank in ROOM_RANK.items() if rank > eligible_rank]
        if upgrade_rooms:
            room_category = rng.choice(upgrade_rooms)
    room_upgrade = ROOM_RANK[room_category] > ROOM_RANK[room_rent_limit]
    room_upgrade_medically_necessary = bool(room_upgrade and rng.random() < 0.45)
    lower_room_available = bool(room_upgrade and rng.random() < 0.65)
    is_high_end_room = room_category in HIGH_END_ROOMS

    hospital_tier = weighted_choice(rng, TIER_WEIGHTS)
    hospital_type = {
        "Tier 1": "private_corporate",
        "Tier 2": "private_small",
        "Tier 3": rng.choice(["government", "clinic"]),
    }[hospital_tier]

    severity_group_factor = {
        "cardiac": 1.4,
        "endocrine": 1.0,
        "orthopedic": 1.2,
        "oncology": 1.6,
        "respiratory": 1.2,
        "gastro": 1.1,
        "renal": 1.5,
        "maternity": 1.0,
        "neuro": 1.3,
        "other": 0.8,
    }[diagnosis_group]
    tier_factor = {"Tier 1": 1.30, "Tier 2": 1.00, "Tier 3": 0.70}[hospital_tier]
    length_of_stay = int(
        rng.triangular(1, 18, 4 if severity_group_factor < 1.2 else 7)
    )
    icu_days = (
        rng.randint(1, 7)
        if severity_group_factor >= 1.3 and rng.random() < 0.65
        else rng.randint(0, 2)
    )
    severity = icu_days * 2 + length_of_stay / 5.0

    base_bill = sum_insured * rng.uniform(0.05, 0.55)
    hospital_bill = base_bill * severity_group_factor * tier_factor
    if rng.random() < 0.12:
        hospital_bill = sum_insured * rng.uniform(1.05, 1.60)
    hospital_bill = max(10_000, int(round(hospital_bill)))

    pre_expense = int(round(hospital_bill * rng.uniform(0.0, 0.08)))
    post_expense = int(round(hospital_bill * rng.uniform(0.0, 0.06)))
    if room_upgrade or is_high_end_room:
        non_payable = int(round(hospital_bill * rng.uniform(0.10, 0.34)))
    elif rng.random() < 0.28:
        non_payable = int(round(hospital_bill * rng.uniform(0.16, 0.32)))
    else:
        non_payable = int(round(hospital_bill * rng.uniform(0.0, 0.12)))
    deductible = rng.choice([0, 5_000, 10_000, 15_000, 25_000, 50_000])
    co_pay = int(round(hospital_bill * rng.uniform(0.0, 0.10)))
    total_claim = max(
        0,
        hospital_bill + pre_expense + post_expense - non_payable - deductible - co_pay,
    )
    claim_to_sum_ratio = total_claim / sum_insured if sum_insured else 0.0
    non_payable_share = non_payable / hospital_bill if hospital_bill else 0.0

    if rng.random() < 0.22:
        documentation_completeness = round(rng.uniform(0.20, 0.59), 2)
    else:
        documentation_completeness = round(rng.uniform(0.60, 1.00), 2)
    if documentation_completeness >= 0.85:
        documentation_status = "complete"
    elif documentation_completeness >= 0.60:
        documentation_status = "partial"
    else:
        documentation_status = "missing"
    essential_document_missing = bool(
        documentation_completeness < 0.60 and rng.random() < 0.60
    )
    missing_documents_count = (
        rng.randint(1, 3) if documentation_completeness < 0.60 else 0
    )
    policy_rider = bool(rng.random() < 0.35)
    cashless_claim = int(rng.random() < 0.62)

    row: dict[str, Any] = {
        "claim_id": f"V2-CLM-{index + 1:05d}",
        "policy_id": f"V2-POL-{index + 1:05d}",
        "customer_name": f"Synthetic Customer {index + 1:05d}",
        "gender": gender,
        "age": age,
        "marital_status": marital_status,
        "state": state,
        "city": city,
        "pincode": rng.randint(110001, 855117),
        "aadhaar_masked": f"XXXX-XXXX-{rng.randint(1000, 9999)}",
        "occupation_type": rng.choice(OCCUPATIONS),
        "annual_income_inr": rng.choice(
            [200_000, 300_000, 450_000, 600_000, 900_000, 1_200_000, 1_800_000, 2_500_000]
        ),
        "bmi": bmi,
        "tobacco_usage": rng.choice(["never", "former", "current"]),
        "alcohol_units_per_week": rng.randint(0, 21),
        "physical_activity_level": rng.choice(["low", "moderate", "high"]),
        "diet_type": rng.choice(["vegetarian", "non_vegetarian", "mixed"]),
        "has_diabetes": has_diabetes,
        "has_hypertension": has_hypertension,
        "family_history_cardiac": family_history,
        "stress_level_score": stress_level,
        "policy_type": policy_type,
        "sum_insured": sum_insured,
        "policy_start_date": policy_start.isoformat(),
        "claim_date": claim_date.isoformat(),
        "policy_tenure_months": tenure_months,
        "past_claims_count": past_claims,
        "waiting_period_months": waiting_period_months,
        "ped_waiting_period_months": ped_waiting_period_months,
        "waiting_period_served": int(waiting_period_served),
        "ped_waiting_served": int(ped_waiting_served),
        "waiting_period_applicable": int(waiting_period_applicable),
        "condition_disclosed": int(condition_disclosed),
        "room_rent_limit": room_rent_limit,
        "room_upgrade": int(room_upgrade),
        "room_upgrade_medically_necessary": int(room_upgrade_medically_necessary),
        "lower_room_available": int(lower_room_available),
        "is_high_end_room": int(is_high_end_room),
        "hospital_name": f"{rng.choice(HOSPITAL_PREFIXES)} {rng.choice(HOSPITAL_SUFFIXES)}",
        "hospital_tier": hospital_tier,
        "hospital_type": hospital_type,
        "room_category": room_category,
        "icu_days": icu_days,
        "length_of_stay": length_of_stay,
        "cashless_claim": cashless_claim,
        "agent_channel": rng.choice(["direct", "agent", "broker", "online"]),
        "hospital_bill_amount": hospital_bill,
        "pre_hospitalization_expense": pre_expense,
        "post_hospitalization_expense": post_expense,
        "non_payable_items": non_payable,
        "deductible_amount": deductible,
        "co_pay_amount": co_pay,
        "total_claim_amount": total_claim,
        "claim_to_sum_ratio": round(claim_to_sum_ratio, 4),
        "non_payable_share": round(non_payable_share, 4),
        "severity": round(severity, 4),
        "pre_existing_proxy": int(has_diabetes or has_hypertension or family_history),
        "diagnosis_group": diagnosis_group,
        "diagnosis_code": diagnosis_code,
        "has_pre_existing_condition": int(pre_existing),
        "claim_exceeds_sum_insured": int(total_claim > sum_insured),
        "documentation_completeness": documentation_completeness,
        "documentation_status": documentation_status,
        "essential_document_missing": int(essential_document_missing),
        "missing_documents_count": missing_documents_count,
        "policy_rider": int(policy_rider),
        "insurer_decision": "rejected",
        "is_synthetic_label": True,
        "label_source": LABEL_SOURCE,
        "data_version": DATA_VERSION,
        "synthetic_generator": GENERATOR_NAME,
        "label_rule_version": f"v2.1_threshold_flip_{label_flip_rate:.2f}",
        "label_flip_rate": label_flip_rate,
    }

    row["rejection_reason"] = derive_rejection_reason(row)
    row["ombudsman_ruling"] = derive_ruling(row, rng, flip_rate=label_flip_rate)
    row["claim_description"] = build_description(row)
    return row


def generate_rows(
    rows: int,
    seed: int = 2026,
    label_flip_rate: float = LABEL_FLIP_RATE,
) -> list[dict[str, Any]]:
    if not 2_000 <= rows <= 5_000:
        raise ValueError("rows must be between 2,000 and 5,000")
    if not 0.0 <= label_flip_rate <= 0.5:
        raise ValueError("label_flip_rate must be between 0.0 and 0.5")
    rng = random.Random(seed)
    generated: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()
    attempts = 0
    max_attempts = rows * 60

    while len(generated) < rows and attempts < max_attempts:
        attempts += 1
        candidate = _generate_candidate(rng, len(generated), label_flip_rate)
        key = signature(candidate)
        if key in seen:
            continue
        seen.add(key)
        generated.append(candidate)

    if len(generated) < rows:
        raise RuntimeError(
            f"Could only generate {len(generated)} unique rows in {attempts} attempts"
        )
    return generated


def main(argv: list[str] | None = None) -> None:
    config = load_config()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rows",
        type=int,
        default=DEFAULT_ROWS,
        help="Number of synthetic claims (2,000-5,000).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=2026,
        help="Random seed for reproducibility.",
    )
    parser.add_argument(
        "--label-flip-rate",
        type=float,
        default=LABEL_FLIP_RATE,
        help=(
            "Share of threshold-based rulings flipped to model adjudicator "
            "discretion (0.0-0.5). Default: %(default)s."
        ),
    )
    parser.add_argument(
        "--out",
        default="data/ombudsman_v2/claims.csv",
        help="Output CSV path, relative to the ml_rl root.",
    )
    args = parser.parse_args(argv)

    out_path = project_path(args.out)
    ensure_dir(out_path.parent)
    rows = generate_rows(args.rows, args.seed, args.label_flip_rate)
    with out_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=HEADER)
        writer.writeheader()
        writer.writerows(rows)

    rulings = Counter(row["ombudsman_ruling"] for row in rows)
    reasons = Counter(row["rejection_reason"] for row in rows)
    print(f"Wrote {len(rows)} rows to {out_path}")
    print(f"Seed: {args.seed}")
    print(f"Label rule: v2.1_threshold_flip_{args.label_flip_rate:.2f}")
    print(
        "Ruling distribution: "
        f"upheld={rulings['upheld']}, overturned={rulings['overturned']}"
    )
    print("Rejection reasons:")
    for reason, count in reasons.most_common():
        print(f"  {reason}: {count}")


if __name__ == "__main__":
    main()
