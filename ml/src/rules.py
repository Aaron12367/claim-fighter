"""IRDAI-grounded rule heuristics used to simulate ombudsman labels.

These rules are a *proxy ground truth* for the demo dataset. Replace
``ombudsman_ruling`` with real ombudsman outcomes when available.
"""

from __future__ import annotations

import math
import random
import re
from datetime import date, datetime
from typing import Any, Mapping

REJECTION_REASONS = (
    "waiting_period",
    "pre_existing_condition",
    "non_payable_items",
    "room_rent_upgrade",
    "insufficient_documentation",
    "claim_amount_exceeds_sum_insured",
    "no_rejection",
)

REASON_ALIASES = {
    "waiting": "waiting_period",
    "waiting_period": "waiting_period",
    "pre_existing": "pre_existing_condition",
    "preexisting": "pre_existing_condition",
    "ped": "pre_existing_condition",
    "non_payable": "non_payable_items",
    "nonpayable": "non_payable_items",
    "room_rent": "room_rent_upgrade",
    "room_upgrade": "room_rent_upgrade",
    "documentation": "insufficient_documentation",
    "documents": "insufficient_documentation",
    "sum_insured": "claim_amount_exceeds_sum_insured",
    "amount_exceeds": "claim_amount_exceeds_sum_insured",
    "deductible_or_copay_review": "non_payable_items",
    "manual_documentation_review": "insufficient_documentation",
    "simulated_deductible_or_copay_review": "non_payable_items",
    "simulated_manual_documentation_review": "insufficient_documentation",
    "simulated_sum_insured_review": "claim_amount_exceeds_sum_insured",
    "no_rejection": "no_rejection",
    "none": "no_rejection",
    "approved": "no_rejection",
}

DIAGNOSIS_BY_REASON = {
    "waiting_period": "Z00",
    "pre_existing_condition": "I10",
    "non_payable_items": "Z51",
    "room_rent_upgrade": "Z51",
    "insufficient_documentation": "Z00",
    "claim_amount_exceeds_sum_insured": "Z51",
    "no_rejection": "Z00",
}

UPGRADE_ROOMS = {"deluxe", "super deluxe", "private", "suite"}


def clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def to_float(value: Any) -> float:
    """Parse floats, ints, bools and strings like '₹151,678'."""
    if value is None:
        return 0.0
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    if isinstance(value, (int, float)):
        try:
            return float(value) if not math.isnan(float(value)) else 0.0
        except (TypeError, ValueError):
            return 0.0
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null"}:
        return 0.0
    cleaned = re.sub(r"[^0-9.\-]", "", text)
    if cleaned in {"", "-", "."}:
        return 0.0
    try:
        return float(cleaned)
    except ValueError:
        return 0.0


def as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    return str(value or "").strip().lower() in {"1", "true", "yes", "y", "t"}


def normalize_reason(value: Any) -> str:
    text = str(value or "").strip().lower()
    text = text.replace("-", "_").replace(" ", "_")
    text = re.sub(r"_+", "_", text).strip("_")

    if text in REJECTION_REASONS:
        return text

    for alias, canonical in REASON_ALIASES.items():
        if alias in text:
            return canonical

    if "room" in text or "rent" in text:
        return "room_rent_upgrade"
    if "document" in text:
        return "insufficient_documentation"
    if "payable" in text:
        return "non_payable_items"
    if "existing" in text or "ped" in text:
        return "pre_existing_condition"
    if "wait" in text:
        return "waiting_period"
    return "insufficient_documentation"


def clean_category(value: Any) -> str:
    """Normalize noisy categorical text such as 'semi- private' or 'fa mily_ oater'."""
    text = str(value or "").strip().lower()
    text = re.sub(r"[\s\-]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("_")
    return text or "unknown"


def normalize_hospital_tier(value: Any) -> str:
    text = clean_category(value)
    if "private_corporate" in text or "corporate" in text or "1" in text:
        return "Tier 1"
    if "govt" in text or "government" in text or "3" in text or "clinic" in text:
        return "Tier 3"
    if "private_small" in text or "small" in text:
        return "Tier 2"
    if "tier" in text and "2" in text:
        return "Tier 2"
    return "Tier 2"


def normalize_room_category(value: Any) -> str:
    text = clean_category(value)
    if "super" in text and "deluxe" in text:
        return "Super Deluxe"
    if "semi_private" in text or "semi-private" in text:
        return "Semi-Private"
    if "deluxe" in text:
        return "Deluxe"
    if "general" in text:
        return "General Ward"
    if "private" in text:
        return "Private"
    if "suite" in text:
        return "Suite"
    if "shared" in text:
        return "Shared"
    return "Standard"


def is_upgrade_room(value: Any) -> bool:
    return normalize_room_category(value).lower() in UPGRADE_ROOMS


def diagnosis_for(
    reason: Any,
    has_diabetes: bool | int | str = False,
    has_hypertension: bool | int | str = False,
) -> str:
    normalized = normalize_reason(reason)
    if normalized == "pre_existing_condition":
        if as_bool(has_diabetes):
            return "E11"
        if as_bool(has_hypertension):
            return "I10"
    return DIAGNOSIS_BY_REASON.get(normalized, "R69")


def _parse_date(value: Any) -> date | None:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    text = str(value or "").strip()
    if not text:
        return None
    text = text[:10]
    for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%m/%d/%Y"):
        try:
            return datetime.strptime(text, fmt).date()
        except ValueError:
            continue
    return None


def months_between(start: Any, end: Any) -> int:
    start_date = _parse_date(start)
    end_date = _parse_date(end)
    if start_date is None or end_date is None:
        return 0
    months = (end_date.year - start_date.year) * 12 + (end_date.month - start_date.month)
    if end_date.day < start_date.day:
        months -= 1
    return max(0, months)


def overturn_probability(row: Mapping[str, Any]) -> float:
    """Estimate P(ombudsman overturns the rejection) from claim facts."""
    reason = normalize_reason(row.get("rejection_reason"))
    tenure = to_float(row.get("policy_tenure_months"))
    if tenure <= 0:
        tenure = months_between(row.get("policy_start_date"), row.get("claim_date"))

    age = to_float(row.get("age"))
    bill = to_float(row.get("hospital_bill_amount"))
    total = to_float(row.get("total_claim_amount", row.get("amount")))
    sum_insured = to_float(row.get("sum_insured"))
    non_payable = to_float(row.get("non_payable_items"))
    icu_days = to_float(row.get("icu_days"))
    stay = to_float(row.get("length_of_stay"))
    past_claims = to_float(row.get("past_claims_count"))

    severity = icu_days * 2 + stay / 5.0
    non_payable_share = non_payable / bill if bill > 0 else 0.0
    claim_ratio = total / sum_insured if sum_insured > 0 else 0.0

    # Strong reason-level signal keeps the synthetic labels learnable.
    if reason == "waiting_period":
        prob = 0.22 if tenure < 12 else 0.78
        if tenure >= 36:
            prob = 0.84
    elif reason == "pre_existing_condition":
        prob = 0.20 if tenure < 24 else 0.78
        if tenure >= 60:
            prob = 0.84
    elif reason == "non_payable_items":
        prob = 0.22 if non_payable_share > 0.18 else 0.78
    elif reason == "room_rent_upgrade":
        upgrade = is_upgrade_room(row.get("room_category"))
        if upgrade and severity >= 3:
            prob = 0.82
        elif upgrade:
            prob = 0.62
        else:
            prob = 0.25
    elif reason == "insufficient_documentation":
        prob = 0.78 if as_bool(row.get("cashless_claim")) else 0.28
    elif reason == "claim_amount_exceeds_sum_insured":
        prob = 0.78 if claim_ratio <= 1.0 else 0.22
    else:
        prob = 0.50

    if 0.20 <= claim_ratio <= 0.80:
        prob += 0.03
    elif claim_ratio > 1.20:
        prob -= 0.03

    if severity >= 4:
        prob += 0.02
    if past_claims >= 4:
        prob -= 0.02
    if age >= 60:
        prob += 0.01

    return clamp(prob, 0.05, 0.95)


def derive_ombudsman_ruling(
    row: Mapping[str, Any],
    noise: float = 0.04,
    rng: random.Random | None = None,
) -> str:
    """Create a noisy simulated ruling label from IRDAI-style heuristics."""
    generator = rng or random
    probability = clamp(
        overturn_probability(row) + generator.uniform(-noise, noise),
        0.02,
        0.98,
    )
    return "overturned" if generator.random() < probability else "upheld"


def build_neutral_claim_description(row: Mapping[str, Any]) -> str:
    """Facts-only description with no rejection/approval wording.

    Used by the quick filter and by the honest ``claim_status`` mode. It keeps
    claim facts (tenure, amounts, room, severity, health flags) and excludes
    the rejection reason and any diagnosis code derived from it.
    """
    amount = to_float(row.get("total_claim_amount", row.get("amount")))
    age = int(to_float(row.get("age")) or 45)
    tenure = int(to_float(row.get("policy_tenure_months")) or 24)
    tier = normalize_hospital_tier(row.get("hospital_tier"))
    room = normalize_room_category(row.get("room_category"))
    icu_days = int(to_float(row.get("icu_days")))
    stay = int(to_float(row.get("length_of_stay")))
    sum_insured = to_float(row.get("sum_insured"))
    non_payable = to_float(row.get("non_payable_items"))
    cashless = "yes" if as_bool(row.get("cashless_claim")) else "no"
    diabetes = "yes" if as_bool(row.get("has_diabetes")) else "no"
    hypertension = "yes" if as_bool(row.get("has_hypertension")) else "no"
    return (
        f"Patient aged {age} with diabetes {diabetes} and hypertension {hypertension} "
        f"was treated at a {tier} hospital in a {room} room for {stay} days, "
        f"including {icu_days} ICU days. Policy tenure was {tenure} months. "
        f"The net claim was INR {amount:,.0f} against a sum insured of "
        f"INR {sum_insured:,.0f}. Non-payable items were INR {non_payable:,.0f} "
        f"and the claim was cashless {cashless}."
    )


def build_claim_description(row: Mapping[str, Any]) -> str:
    reason = normalize_reason(row.get("rejection_reason"))
    amount = to_float(row.get("total_claim_amount", row.get("amount")))
    age = int(to_float(row.get("age")) or 45)
    tenure = int(to_float(row.get("policy_tenure_months")) or 24)
    tier = normalize_hospital_tier(row.get("hospital_tier"))
    room = normalize_room_category(row.get("room_category"))
    icu_days = int(to_float(row.get("icu_days")))
    stay = int(to_float(row.get("length_of_stay")))
    dx = diagnosis_for(
        reason,
        row.get("has_diabetes"),
        row.get("has_hypertension"),
    )

    base = (
        f"Patient aged {age} with diagnosis code {dx} was treated at a {tier} hospital "
        f"in a {room} room for {stay} days, including {icu_days} ICU days. "
        f"The policy had been active for {tenure} months and the net claim was "
        f"INR {amount:,.0f}."
    )

    reason_texts = {
        "waiting_period": (
            "The insurer rejected the claim citing the waiting period, but the "
            "treatment timing and policy tenure are disputed."
        ),
        "pre_existing_condition": (
            "The insurer alleged a pre-existing condition exclusion; the claimant "
            "argues the waiting period had already expired."
        ),
        "non_payable_items": (
            "The rejection relies on non-payable item deductions and the "
            "reasonableness of those deductions is contested."
        ),
        "room_rent_upgrade": (
            "The rejection disputes room rent categorization and upgrade charges "
            "despite documented clinical necessity."
        ),
        "insufficient_documentation": (
            "The claim was rejected for insufficient documents even though the "
            "hospital bill and discharge summary were submitted."
        ),
        "claim_amount_exceeds_sum_insured": (
            "The insurer states that the billed amount exceeds the sum insured; "
            "the net claim needs review against policy limits."
        ),
        "no_rejection": (
            "The claim was approved after routine review and no exclusion dispute "
            "was recorded."
        ),
    }

    return f"{base} {reason_texts.get(reason, reason_texts['insufficient_documentation'])}"
