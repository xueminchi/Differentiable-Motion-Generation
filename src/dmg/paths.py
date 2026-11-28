"""Package-relative path utilities for assets and default configurations."""

from __future__ import annotations

from pathlib import Path


def repo_root() -> Path:
    """Return the repository root directory containing `assets/` and `configs/`."""
    # src/dmg/paths.py -> parents[2] is repo root
    candidate = Path(__file__).resolve().parents[2]
    if (candidate / "assets").exists():
        return candidate
    return Path.cwd()


def assets_dir() -> Path:
    return repo_root() / "assets"


def models_dir() -> Path:
    return assets_dir() / "models"


def benchmarks_dir() -> Path:
    return assets_dir() / "benchmarks"


def configs_dir() -> Path:
    return repo_root() / "configs"


def model_path(filename: str) -> Path:
    path = models_dir() / filename
    if not path.exists():
        raise FileNotFoundError(f"Pretrained model not found: {path}")
    return path


def benchmark_csv_path(filename: str) -> Path:
    path = benchmarks_dir() / filename
    if not path.exists():
        raise FileNotFoundError(f"Benchmark CSV not found: {path}")
    return path


def config_path(filename: str) -> Path:
    path = Path(filename)
    if path.exists():
        return path
    resolved = configs_dir() / filename
    if not resolved.exists():
        raise FileNotFoundError(f"Config file not found: {filename} (also checked {resolved})")
    return resolved
