from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from clara.utils.paths import repo_root


def _env_path(var_name: str) -> str | None:
    val = os.environ.get(var_name)
    if val is None:
        return None
    val = val.strip()
    return val or None


@lru_cache(maxsize=1)
def vpair_data_root() -> Path:
    """Root directory of the VPAIR dataset.

    Configure via `VPAIR_DATA_ROOT`. If not set, defaults to:
    `<repo_root>/data/external/vpair`.
    """
    p = _env_path("VPAIR_DATA_ROOT")
    if p:
        return Path(p).expanduser().resolve()
    return repo_root() / "data" / "external" / "vpair"


def _resolve_artifacts_root(base: Path) -> Path:
    """Allow both `<root>/...files` and `<root>/vpair_artifacts/...files` layouts."""
    base = base.expanduser().resolve()
    probe = base / "drone_embeddings.npy"
    if probe.exists():
        return base

    nested = base / "vpair_artifacts"
    nested_probe = nested / "drone_embeddings.npy"
    if nested_probe.exists():
        return nested

    if nested.exists():
        return nested
    return base


@lru_cache(maxsize=1)
def vpair_artifacts_root() -> Path:
    """Root directory for derived artifacts (embeddings, metadata, selections).

    Configure via `VPAIR_ARTIFACTS_ROOT`. Accepts either:
    - a directory that directly contains embeddings/metadata files, or
    - its parent directory containing `vpair_artifacts/`.
    If not set, defaults to `<repo_root>/data/processed/vpair_artifacts`.
    """
    p = _env_path("VPAIR_ARTIFACTS_ROOT") or _env_path("VPAIR_DEMO_DATA_ROOT")
    if p:
        return _resolve_artifacts_root(Path(p))
    return _resolve_artifacts_root(repo_root() / "data" / "processed" / "vpair_artifacts")


# --- Canonical VPAIR folders (may be overridden by local dataset layout) ------

def queries_dir() -> Path:
    return vpair_data_root() / "queries"


def reference_dir() -> Path:
    return vpair_data_root() / "reference_views"


def poses_csv_path() -> Path:
    return vpair_data_root() / "poses_with_labels.csv"


# --- Derived VPAIR artifacts (embeddings + metadata) --------------------------

def drone_image_embeddings_path() -> Path:
    return vpair_artifacts_root() / "drone_embeddings.npy"


def satellite_image_embeddings_path() -> Path:
    return vpair_artifacts_root() / "satellite_embeddings.npy"


def drone_building_embeddings_path() -> Path:
    return vpair_artifacts_root() / "drone_building_embeddings.npy"


def satellite_building_embeddings_path() -> Path:
    return vpair_artifacts_root() / "satellite_building_embeddings.npy"


def drone_building_metadata_path() -> Path:
    return vpair_artifacts_root() / "drone_building_embeddings_metadata.csv"


def satellite_building_metadata_path() -> Path:
    return vpair_artifacts_root() / "satellite_building_embeddings_metadata.csv"


def satellite_building_metadata_landmarks_path() -> Path:
    return vpair_artifacts_root() / "satellite_building_embeddings_metadata_landmarks.csv"


def satellite_to_drone_matches_path() -> Path:
    return vpair_artifacts_root() / "satellite_to_drone_buildings_matches.csv"


def landmark_selection_root() -> Path:
    return vpair_artifacts_root() / "landmark_selection"


def annotation_traces_root() -> Path:
    return vpair_artifacts_root() / "buildings_annotation_agent" / "traces"


def benchmark_csv_path() -> Path:
    return vpair_artifacts_root() / "buildings_annotation_agent" / "benchmark_dataset.csv"
