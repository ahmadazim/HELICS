from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .simple_yaml import safe_load


DEFAULT_OUTPUT_DIRS = (
    "logs",
    "metadata",
    "harmonized",
    "overlap_sets",
    "maf",
    "ld_blocks",
    "ld_blocks/large",
    "ld_blocks/medium",
    "ld_blocks/small",
    "ld_blocks/manifests",
    "ld_decay",
    "king",
    "pca",
    "reports",
)


@dataclass(frozen=True)
class LiftoverConfig:
    hg19_to_hg38_chain: Path | None = None
    hg38_to_hg19_chain: Path | None = None


@dataclass(frozen=True)
class SampleSizeConfig:
    ld_blocks_large: int = 200
    ld_blocks_medium: int = 200
    ld_blocks_small: int = 200
    ld_decay_anchor_snps: int = 5000
    king_max_samples: int = 10000


@dataclass(frozen=True)
class ToolPathConfig:
    plink2: str = "plink2"
    plink: str = "plink"
    king: str = "king"
    bcftools: str = "bcftools"
    python: str = "python"
    crossmap: str = "CrossMap"


@dataclass(frozen=True)
class KingThresholdConfig:
    first_degree: float = 0.177
    second_degree: float = 0.0884
    third_degree: float = 0.0442
    fourth_degree: float = 0.0221


@dataclass(frozen=True)
class BenchmarkConfig:
    config_path: Path
    root_dir: Path
    synthetic_prefix: Path
    ukb_prefix: Path
    kg_prefix: Path
    ld_block_dir: Path
    target_build: str = "hg19"
    synthetic_build: str | None = None
    ukb_build: str | None = "hg19"
    kg_build: str | None = "hg19"
    liftover: LiftoverConfig = field(default_factory=LiftoverConfig)
    sample_sizes: SampleSizeConfig = field(default_factory=SampleSizeConfig)
    random_seed: int = 1
    tool_paths: ToolPathConfig = field(default_factory=ToolPathConfig)
    king_degree_thresholds: KingThresholdConfig = field(default_factory=KingThresholdConfig)

    @property
    def metadata_dir(self) -> Path:
        return self.root_dir / "metadata"

    @property
    def logs_dir(self) -> Path:
        return self.root_dir / "logs"

    @property
    def harmonized_dir(self) -> Path:
        return self.root_dir / "harmonized"

    @property
    def overlap_sets_dir(self) -> Path:
        return self.root_dir / "overlap_sets"


def _expand_path(value: str | None, base_dir: Path) -> Path | None:
    if value in (None, ""):
        return None
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = (base_dir / path).resolve()
    return path


def _load_nested_dataclass(raw: dict[str, Any], key: str, cls: Any) -> Any:
    value = raw.get(key) or {}
    allowed = getattr(cls, "__dataclass_fields__", {})
    filtered = {name: field_value for name, field_value in value.items() if name in allowed}
    return cls(**filtered)


def load_config(config_path: Path) -> BenchmarkConfig:
    config_path = config_path.expanduser().resolve()
    with config_path.open("r", encoding="utf-8") as handle:
        raw = safe_load(handle) or {}

    base_dir = config_path.parent
    root_dir = _expand_path(raw.get("output_root"), base_dir) or base_dir

    liftover_raw = raw.get("liftover") or {}
    liftover = LiftoverConfig(
        hg19_to_hg38_chain=_expand_path(liftover_raw.get("hg19_to_hg38_chain"), base_dir),
        hg38_to_hg19_chain=_expand_path(liftover_raw.get("hg38_to_hg19_chain"), base_dir),
    )

    config = BenchmarkConfig(
        config_path=config_path,
        root_dir=root_dir,
        synthetic_prefix=_expand_path(raw["synthetic_prefix"], base_dir),
        ukb_prefix=_expand_path(raw["ukb_prefix"], base_dir),
        kg_prefix=_expand_path(raw["kg_prefix"], base_dir),
        ld_block_dir=_expand_path(raw["ld_block_dir"], base_dir),
        target_build=str(raw.get("target_build", "hg19")).lower(),
        synthetic_build=(str(raw["synthetic_build"]).lower() if raw.get("synthetic_build") else None),
        ukb_build=(str(raw.get("ukb_build", "hg19")).lower() if raw.get("ukb_build") else None),
        kg_build=(str(raw.get("kg_build", "hg19")).lower() if raw.get("kg_build") else None),
        liftover=liftover,
        sample_sizes=_load_nested_dataclass(raw, "sample_sizes", SampleSizeConfig),
        random_seed=int(raw.get("random_seed", 1)),
        tool_paths=_load_nested_dataclass(raw, "tool_paths", ToolPathConfig),
        king_degree_thresholds=_load_nested_dataclass(raw, "king_degree_thresholds", KingThresholdConfig),
    )
    return config
