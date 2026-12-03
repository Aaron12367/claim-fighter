"""Train the TF-IDF + Naive Bayes quick filter.

By default the text is built from claim facts only
(``build_neutral_claim_description``). It does not use the stored
``claim_description`` or ``rejection_reason``, because both contain
decision-derived wording that would leak the target. The explicit
``--text-source legacy`` option restores the old reason-laden description for
the rule-reproduction demo. For the honest ``claim_status`` audit see
``src.audit_claim_status`` and ``docs/audit_report.md``.
"""

from __future__ import annotations

import argparse

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

from .config import load_config
from .metrics import classification_metrics
from .preprocess import DECISION_DERIVED_COLUMNS, _derive_features, load_raw_csv
from .rules import build_neutral_claim_description
from .utils import now_iso, project_path, save_json

SEMANTICS = "P(ombudsman overturns rejection)"


def main(argv: list[str] | None = None) -> None:
    config = load_config()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", default=None, help="Raw claims CSV path.")
    parser.add_argument(
        "--out",
        default=config["paths"]["models"],
        help="Model output directory.",
    )
    parser.add_argument(
        "--text-source",
        choices=["neutral", "legacy"],
        default="neutral",
        help=(
            "neutral (default): facts-only description. "
            "legacy: stored claim_description, used by the rule-reproduction demo."
        ),
    )
    args = parser.parse_args(argv)

    model_dir = project_path(args.out)
    model_dir.mkdir(parents=True, exist_ok=True)

    frame = load_raw_csv(args.csv)
    required = {"ombudsman_ruling"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    labels = (
        frame["ombudsman_ruling"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map({"upheld": 0, "overturned": 1})
    )
    valid = labels.notna()
    if args.text_source == "legacy":
        if "claim_description" not in frame.columns:
            raise ValueError("Legacy text mode requires 'claim_description'.")
        texts = frame.loc[valid, "claim_description"].fillna("").astype(str)
    else:
        derived = _derive_features(frame)
        texts = derived.loc[valid].apply(build_neutral_claim_description, axis=1)
    targets = labels.loc[valid].astype(int)

    if targets.nunique() < 2:
        raise ValueError("Need both 'upheld' and 'overturned' labels to train.")

    x_train, x_test, y_train, y_test = train_test_split(
        texts,
        targets,
        test_size=float(config["split"]["test_size"]),
        random_state=int(config["split"]["random_state"]),
        stratify=targets,
    )

    vectorizer = TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        min_df=2,
        max_features=5000,
        sublinear_tf=True,
        strip_accents="unicode",
    )
    x_train_tfidf = vectorizer.fit_transform(x_train)
    x_test_tfidf = vectorizer.transform(x_test)

    model = MultinomialNB(alpha=0.5)
    model.fit(x_train_tfidf, y_train)
    probability = model.predict_proba(x_test_tfidf)[:, 1]

    metrics = classification_metrics(
        y_test,
        probability,
        threshold=float(config["model"]["flag_threshold"]),
    )

    joblib.dump(vectorizer, model_dir / "vectorizer.joblib")
    joblib.dump(model, model_dir / "nb_text.joblib")
    save_json(
        model_dir / "metrics_text.json",
        {
            "model": "nb_text",
            "semantics": SEMANTICS,
            "generated_at": now_iso(),
            "n_rows": int(len(frame)),
            "n_train": int(len(x_train)),
            "n_test": int(len(x_test)),
            "label_mapping": {"0": "upheld", "1": "overturned"},
            "text_source": (
                "neutral_facts_only"
                if args.text_source == "neutral"
                else "legacy_claim_description"
            ),
            "excluded_columns": (
                list(DECISION_DERIVED_COLUMNS)
                if args.text_source == "neutral"
                else []
            ),
            "preprocessing": "TF-IDF fit on training split only",
            "warning": (
                "Synthetic rule-proxy labels, not verified IRDAI decisions. "
                "Use these metrics as a pipeline sanity check, not real-world accuracy."
            ),
            **metrics,
        },
    )

    print(
        "nb_text: "
        f"accuracy={metrics['accuracy']:.3f} "
        f"f1={metrics['f1']:.3f} "
        f"roc_auc={metrics['roc_auc']}"
    )


if __name__ == "__main__":
    main()
