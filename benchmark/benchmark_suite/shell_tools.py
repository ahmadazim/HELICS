from __future__ import annotations

import json
import shutil
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib import metadata as importlib_metadata
from importlib.util import find_spec
from pathlib import Path
from typing import Iterable

from .config import BenchmarkConfig, DEFAULT_OUTPUT_DIRS
from .simple_yaml import safe_dump, safe_load


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class CommandResult:
    command: list[str]
    stdout: str
    stderr: str
    returncode: int


class PipelineContext:
    def __init__(self, config: BenchmarkConfig):
        self.config = config
        self.run_manifest_path = config.metadata_dir / "run_manifest.yaml"
        self.command_log_path = config.logs_dir / "commands.log"
        self._mkdir_output_tree()
        self._ensure_manifest()

    def _mkdir_output_tree(self) -> None:
        self.config.root_dir.mkdir(parents=True, exist_ok=True)
        for rel_path in DEFAULT_OUTPUT_DIRS:
            (self.config.root_dir / rel_path).mkdir(parents=True, exist_ok=True)

    def _ensure_manifest(self) -> None:
        if self.run_manifest_path.exists():
            return
        data = {
            "input_prefixes": {
                "synthetic": str(self.config.synthetic_prefix),
                "ukb": str(self.config.ukb_prefix),
                "kg": str(self.config.kg_prefix),
            },
            "target_build": self.config.target_build,
            "seed": self.config.random_seed,
            "created_at": utc_now(),
            "updated_at": utc_now(),
            "software_versions": {},
            "commands": [],
            "overlap_counts": {},
            "notes": [],
        }
        with self.run_manifest_path.open("w", encoding="utf-8") as handle:
            safe_dump(data, stream=handle, sort_keys=False)

    def read_manifest(self) -> dict:
        with self.run_manifest_path.open("r", encoding="utf-8") as handle:
            return safe_load(handle) or {}

    def write_manifest(self, data: dict) -> None:
        data["updated_at"] = utc_now()
        with self.run_manifest_path.open("w", encoding="utf-8") as handle:
            safe_dump(data, stream=handle, sort_keys=False)

    def append_command(self, command: Iterable[str]) -> None:
        data = self.read_manifest()
        commands = data.setdefault("commands", [])
        commands.append({"timestamp": utc_now(), "argv": list(command)})
        self.write_manifest(data)
        with self.command_log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"timestamp": utc_now(), "argv": list(command)}) + "\n")

    def set_software_version(self, name: str, value: str) -> None:
        data = self.read_manifest()
        versions = data.setdefault("software_versions", {})
        versions[name] = value
        self.write_manifest(data)

    def set_overlap_count(self, key: str, value: int) -> None:
        data = self.read_manifest()
        overlap_counts = data.setdefault("overlap_counts", {})
        overlap_counts[key] = int(value)
        self.write_manifest(data)

    def add_note(self, note: str) -> None:
        data = self.read_manifest()
        notes = data.setdefault("notes", [])
        notes.append({"timestamp": utc_now(), "message": note})
        self.write_manifest(data)


def require_executable(command: str) -> str:
    resolved = shutil.which(command)
    if resolved is None:
        raise FileNotFoundError(f"Required executable not found on PATH: {command}")
    return resolved


def capture_version(ctx: PipelineContext, name: str, argv: list[str]) -> None:
    try:
        result = subprocess.run(argv, capture_output=True, text=True, check=False)
    except OSError as exc:
        raise FileNotFoundError(f"Failed to execute {argv[0]}: {exc}") from exc
    text = (result.stdout or result.stderr or "").strip().splitlines()
    ctx.set_software_version(name, text[0] if text else "unknown")


def validate_required_tools(ctx: PipelineContext) -> None:
    tools = ctx.config.tool_paths
    required = {
        "plink2": tools.plink2,
        "plink": tools.plink,
        "king": tools.king,
        "bcftools": tools.bcftools,
    }
    for name, command in required.items():
        require_executable(command)
        capture_version(ctx, name, [command, "--help"] if name == "king" else [command, "--version"])

    python_exec = require_executable(tools.python)
    capture_version(ctx, "python", [python_exec, "--version"])

    if find_spec("liftover") is None:
        raise ModuleNotFoundError(
            f"Required Python module 'liftover' is not importable in the active interpreter ({sys.executable})."
        )
    try:
        ctx.set_software_version("liftover", importlib_metadata.version("liftover"))
    except importlib_metadata.PackageNotFoundError:
        ctx.set_software_version("liftover", "importable")

    crossmap_exec = require_executable(tools.crossmap)
    try:
        crossmap_version = importlib_metadata.version("CrossMap")
    except importlib_metadata.PackageNotFoundError:
        crossmap_version = "executable-present"
    ctx.set_software_version("CrossMap", crossmap_version)
    capture_version(ctx, "CrossMap_cli", [crossmap_exec, "--help"])


def run_command(
    ctx: PipelineContext,
    command: list[str],
    *,
    cwd: Path | None = None,
    check: bool = True,
) -> CommandResult:
    ctx.append_command(command)
    proc = subprocess.run(
        command,
        cwd=str(cwd) if cwd else None,
        capture_output=True,
        text=True,
        check=False,
    )
    result = CommandResult(
        command=command,
        stdout=proc.stdout,
        stderr=proc.stderr,
        returncode=proc.returncode,
    )
    if check and proc.returncode != 0:
        raise RuntimeError(
            "Command failed:\n"
            f"argv={command}\n"
            f"returncode={proc.returncode}\n"
            f"stdout={proc.stdout}\n"
            f"stderr={proc.stderr}"
        )
    return result
