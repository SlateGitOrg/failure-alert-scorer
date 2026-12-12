"""Command line interface: simulate, train, evaluate, compare, timeline."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from failure_alert_scorer import __version__
from failure_alert_scorer.pipeline import run_pipeline
from failure_alert_scorer.report import (
    format_compare,
    format_evaluate,
    format_timeline,
    format_train,
)
from failure_alert_scorer.simulate import FleetConfig, asset_ids, simulate_fleet


def _config(args: argparse.Namespace) -> FleetConfig:
    return FleetConfig(seed=args.seed)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="failure-alert-scorer",
        description="Score compressor failure alerts on usable warning, not row-level AUC.",
    )
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--seed", type=int, default=11, help="fleet seed (default 11)")

    p = sub.add_parser("simulate", help="generate the synthetic fleet and summarise it")
    common(p)
    p.add_argument("--out", type=Path, help="directory to write readings, failures, services CSVs")

    p = sub.add_parser("train", help="train the window and next24h models")
    common(p)

    p = sub.add_parser("evaluate", help="event metrics for one model on the test period")
    common(p)
    p.add_argument("--model", choices=["window", "next24h"], default="window")
    p.add_argument("--budget", type=float, default=3.0, help="false episodes per 100 asset-months")

    p = sub.add_parser("compare", help="row AUC beside event metrics for both models")
    common(p)
    p.add_argument("--budget", type=float, default=3.0, help="false episodes per 100 asset-months")

    p = sub.add_parser("timeline", help="alert episodes and failures for one asset")
    common(p)
    p.add_argument("--asset", required=True, help="asset id, e.g. C017")
    p.add_argument("--model", choices=["window", "next24h"], default="window")
    p.add_argument(
        "--threshold",
        type=float,
        help="alert threshold (default: the one that meets --budget on the test rows)",
    )
    p.add_argument("--budget", type=float, default=3.0, help="false episodes per 100 asset-months")
    return parser


def _summarise(fleet) -> str:
    r, f = fleet.readings, fleet.failures
    counts = f["code"].value_counts()
    parts = ", ".join(
        f"{code} {int(counts.get(code, 0))}" for code in ("BEARING", "SEAL", "ELECTRICAL")
    )
    return (
        f"{r['asset_id'].nunique()} assets x {r['hour'].nunique()} readings = {len(r):,} rows\n"
        f"{len(f)} failures ({parts})\n"
        f"{len(fleet.services)} service events, {int(r['in_downtime'].sum()):,} downtime rows"
    )


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "simulate":
            fleet = simulate_fleet(_config(args))
            print(_summarise(fleet))
            if args.out:
                args.out.mkdir(parents=True, exist_ok=True)
                fleet.readings.to_csv(args.out / "readings.csv", index=False)
                fleet.failures.to_csv(args.out / "failures.csv", index=False)
                fleet.services.to_csv(args.out / "services.csv", index=False)
                print(f"wrote readings.csv, failures.csv, services.csv to {args.out}")
            return 0
        if args.command == "timeline" and args.asset not in asset_ids(_config(args).n_assets):
            raise ValueError(f"unknown asset {args.asset!r}")
        run = run_pipeline(_config(args))
        if args.command == "train":
            print(format_train(run))
        elif args.command == "evaluate":
            print(format_evaluate(run, args.model, args.budget))
        elif args.command == "compare":
            print(format_compare(run, args.budget))
        else:
            print(format_timeline(run, args.asset, args.model, args.threshold, args.budget))
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0
