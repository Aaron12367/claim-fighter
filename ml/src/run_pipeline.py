"""One-command build: generate data, train models, compare, smoke-test scoring."""

from __future__ import annotations

import argparse
import json

from . import evaluate, generate_data, score, train_structured, train_text
from .config import load_config
from .utils import load_json, project_path


def main(argv: list[str] | None = None) -> None:
    config = load_config()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rows",
        type=int,
        default=int(config["data"]["default_rows"]),
        help="Rows to generate when synthetic data is needed.",
    )
    parser.add_argument(
        "--skip-generate",
        action="store_true",
        help="Use the existing raw CSV instead of regenerating it.",
    )
    parser.add_argument(
        "--csv",
        default=config["data"]["raw_csv"],
        help="Raw claims CSV path.",
    )
    args = parser.parse_args(argv)

    if not args.skip_generate:
        generate_data.main(
            [
                "--rows",
                str(args.rows),
                "--seed",
                str(config["data"]["seed"]),
                "--out",
                args.csv,
            ]
        )

    train_text.main(["--csv", args.csv])
    train_structured.main(["--csv", args.csv])
    evaluate.main([])

    sample_path = project_path("data", "sample_claim.json")
    if sample_path.exists():
        sample = load_json(sample_path)
        print("\nSmoke test scoring:")
        print(json.dumps(score.score_claim(sample), indent=2))


if __name__ == "__main__":
    main()
