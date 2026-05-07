#!/usr/bin/env python3
from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path
from typing import Callable

from benchmark_suite.config import BenchmarkConfig, load_config
from benchmark_suite.harmonize import run_harmonize
from benchmark_suite.king import run_king
from benchmark_suite.ld_blocks import run_ld_blocks
from benchmark_suite.ld_decay import run_ld_decay
from benchmark_suite.maf import run_maf
from benchmark_suite.pca import run_pca
from benchmark_suite.report import run_report

logger = logging.getLogger(__name__)


def _run_pipeline_step(name: str, fn: Callable[[BenchmarkConfig], None], config: BenchmarkConfig) -> None:
    logger.info("Starting step: %s", name)
    t0 = time.perf_counter()
    try:
        fn(config)
    finally:
        elapsed = time.perf_counter() - t0
        logger.info("Finished step: %s (%.2fs)", name, elapsed)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Synthetic genome benchmark driver.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    for name in (
        "harmonize",
        "maf",
        "ld-blocks",
        "ld-decay",
        "king",
        "pca",
        "report",
        "all",
    ):
        sub = subparsers.add_parser(name)
        sub.add_argument("--config", required=True, type=Path)

    return parser

def run_all(config: BenchmarkConfig) -> None:
    if not logging.root.handlers:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s [%(levelname)s] %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    logger.info(
        "Running full benchmark pipeline (output_root=%s, target_build=%s, seed=%s)",
        config.root_dir,
        config.target_build,
        config.random_seed,
    )
    steps: list[tuple[str, Callable[[BenchmarkConfig], None]]] = [
        ("harmonize", run_harmonize),
        ("maf", run_maf),
        ("ld-blocks", run_ld_blocks),
        ("ld-decay", run_ld_decay),
        ("king", run_king),
        ("pca", run_pca),
        ("report", run_report),
    ]
    for name, fn in steps:
        _run_pipeline_step(name, fn, config)
    logger.info("Full benchmark pipeline completed successfully.")


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    config = load_config(args.config)

    command_map = {
        "harmonize": run_harmonize,
        "maf": run_maf,
        "ld-blocks": run_ld_blocks,
        "ld-decay": run_ld_decay,
        "king": run_king,
        "pca": run_pca,
        "report": run_report,
        "all": run_all,
    }
    command_map[args.command](config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
