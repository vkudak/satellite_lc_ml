"""Command-line interface for export and baseline training."""

from __future__ import annotations

import argparse
import json
from typing import Sequence

from dotenv import load_dotenv

from .config import is_database_enabled, load_lgbm_n_jobs, load_training_source_config
from .data import database_curve_to_prediction_record, export_records
from .db import build_database_url, get_database_lightcurve, iter_database_lightcurves
from .inference import load_model_artifact, predict_record, predict_synthetic_csv
from .train import train_from_jsonl, train_from_sources


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="satellite-lc")
    commands = parser.add_subparsers(dest="command", required=True)

    export_parser = commands.add_parser("export-db", help="export fully confident curves from PostgreSQL")
    export_parser.add_argument("--output", required=True)
    export_parser.add_argument("--batch-size", type=int, default=500)
    export_parser.add_argument("--env-file", default=".env", help="path to the file containing PostgreSQL settings")

    train_parser = commands.add_parser("train", help="train and evaluate a LightGBM classifier")
    train_parser.add_argument(
        "--input",
        help="train the legacy binary model from a labeled JSONL snapshot",
    )
    train_parser.add_argument("--output", required=True, help="directory for model and reports")
    train_parser.add_argument("--test-size", type=float, default=0.2)
    train_parser.add_argument("--seed", type=int, default=42)
    train_parser.add_argument(
        "--env-file",
        default=".env",
        help="environment file for source-based training (used when --input is omitted)",
    )

    predict_parser = commands.add_parser(
        "predict",
        help="predict a state and applicable targets for one curve",
    )
    predict_parser.add_argument(
        "--input",
        required=True,
        help="synthetic CSV path or pg_lc_id=<ID> for a PostgreSQL light curve",
    )
    predict_parser.add_argument("--model", required=True, help="trusted source-aware model.joblib")
    predict_parser.add_argument(
        "--env-file",
        default=".env",
        help="path to the file containing PostgreSQL settings when using pg_lc_id",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "export-db":
        load_dotenv(args.env_file, override=False)
        if not is_database_enabled():
            raise ValueError("The export-db command requires LC_DB=true")
        database_url = build_database_url()
        rows = iter_database_lightcurves(database_url, args.batch_size)
        manifest = export_records(rows, args.output)
    elif args.command == "train":
        load_dotenv(args.env_file, override=False)
        n_jobs = load_lgbm_n_jobs()
        if args.input:
            manifest = train_from_jsonl(
                args.input, args.output, args.test_size, args.seed, n_jobs=n_jobs
            )
        else:
            source_config = load_training_source_config()
            manifest = train_from_sources(
                args.output,
                args.test_size,
                args.seed,
                source_config,
                n_jobs=n_jobs,
            )
    else:
        artifact = load_model_artifact(args.model)
        if args.input.startswith("pg_lc_id="):
            raw_id = args.input.removeprefix("pg_lc_id=")
            if not raw_id.isdecimal() or int(raw_id) < 1:
                raise ValueError("--input pg_lc_id must contain a positive integer ID")
            load_dotenv(args.env_file, override=False)
            database_url = build_database_url()
            lightcurve = get_database_lightcurve(database_url, int(raw_id))
            record = database_curve_to_prediction_record(lightcurve)
            manifest = predict_record(record, artifact)
        else:
            manifest = predict_synthetic_csv(args.input, artifact)
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())