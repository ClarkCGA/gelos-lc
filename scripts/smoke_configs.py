#!/usr/bin/env python
# coding: utf-8
"""Smoke-test experiment configs on a handful of chips before a full run.

Runs the *real* config files in ``configs/`` through the real gelos entry
points (``python -m gelos.generation``, optionally ``python -m gelos.analysis``)
on the smoke dataset, without touching the production output tree: the only
things changed in each config are ``data_version`` and a `` (smoke)`` suffix on
``experiment_name``. Everything is written under ``--out-dir``::

    <out-dir>/raw/<version>/        class-stratified subset (symlinks), if --per-class > 0
    <out-dir>/configs/<stem>.yaml   the rewritten config that was run
    <out-dir>/interim/<version>/<stem>/     embeddings
    <out-dir>/processed/<version>/<stem>/   analysis outputs (--analysis)
    <out-dir>/figures/              figures (--analysis)
    <out-dir>/work/                 working directory of the gelos runs (lightning_logs/)

Example (12 chips, generation only)::

    python scripts/smoke_configs.py configs/exp042_*.yaml configs/exp046_*.yaml \\
        --raw-data-dir /app/data/raw --out-dir /tmp/smoke

The smoke convention follows ``configs/smoke/exp001_prithvi300_smoke.yaml``:
``v0.50.1-smoke`` is a 300-chip class-stratified sample (50 per lulc class) of
v0.50.1 made of symlinks. Model configs need the model weights (HuggingFace
cache or network); precomputed-embedding configs need network access to their
store.
"""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from loguru import logger
import numpy as np
import pyarrow.parquet as pq
import typer
import yaml

app = typer.Typer(add_completion=False)

REPO_ROOT = Path(__file__).resolve().parents[1]
CLASS_COLUMN = "lulc"
# Comma-separated file-name columns of the chip tracker (one per sensor).
PATH_COLUMNS = ("s2l2a_paths", "s1rtc_paths", "lc2l2_paths", "dem_paths")
# t-SNE's default perplexity is 50 and the configs ask for kNN up to k=50.
MIN_CHIPS_FOR_ANALYSIS = 60


class SmokeFailure(Exception):
    """A config did not produce the outputs a full run relies on."""


def build_subset(source_root: Path, subset_root: Path, chip_tracker: str, per_class: int) -> int:
    """Write a class-stratified subset of ``source_root`` made of symlinks.

    Keeps the first ``per_class`` chips of every class in tracker order, copies
    the tracker features untouched and links every file they name to its
    resolved source (the smoke set is itself made of symlinks). Returns the
    number of chips kept.
    """
    tracker = json.loads((source_root / chip_tracker).read_text())
    kept, seen = [], {}
    for feature in tracker["features"]:
        label = feature["properties"][CLASS_COLUMN]
        if seen.get(label, 0) < per_class:
            seen[label] = seen.get(label, 0) + 1
            kept.append(feature)
    if not kept:
        raise SmokeFailure(f"no chips found in {source_root / chip_tracker}")

    if subset_root.exists():
        shutil.rmtree(subset_root)
    subset_root.mkdir(parents=True)
    for feature in kept:
        for column in PATH_COLUMNS:
            for name in filter(None, (feature["properties"].get(column) or "").split(",")):
                (subset_root / name).symlink_to((source_root / name).resolve(strict=True))
    tracker["features"] = kept
    (subset_root / chip_tracker).write_text(json.dumps(tracker))
    logger.info(f"subset: {len(kept)} chips ({per_class} per class, {seen}) -> {subset_root}")
    return len(kept)


def count_chips(data_root: Path, chip_tracker: str) -> int:
    return len(json.loads((data_root / chip_tracker).read_text())["features"])


def prepare_work_dir(out_dir: Path) -> Path:
    """Working directory for the gelos entry points, inside ``out_dir``.

    The pipeline runs them from the repo root, but Lightning writes
    ``lightning_logs/`` to the working directory, so the smoke runs get their
    own. ``custom_modules`` is linked in because terratorch auto-imports it
    from the working directory.
    """
    work_dir = out_dir / "work"
    work_dir.mkdir(parents=True, exist_ok=True)
    link = work_dir / "custom_modules"
    if (REPO_ROOT / "custom_modules").is_dir() and not link.is_symlink():
        link.symlink_to(REPO_ROOT / "custom_modules", target_is_directory=True)
    return work_dir


def run_module(module: str, args: list[str], work_dir: Path) -> None:
    """Run a gelos entry point with the repo importable, as in the pipeline."""
    command = [sys.executable, "-m", module, *args]
    logger.info(f"running: {' '.join(command)}")
    python_path = os.pathsep.join(filter(None, [str(REPO_ROOT), os.environ.get("PYTHONPATH")]))
    env = {
        **os.environ,
        "PYTHONPATH": python_path,
        "PYTHONUNBUFFERED": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    result = subprocess.run(command, cwd=work_dir, env=env)
    if result.returncode != 0:
        raise SmokeFailure(f"{module} exited with code {result.returncode}")


def read_embedding(parquet_path: Path) -> np.ndarray:
    """One chip's embedding as a ``(n_tokens, dim)`` float array."""
    rows = pq.read_table(parquet_path, columns=["embedding"]).column("embedding").to_pylist()
    embedding = np.asarray(rows, dtype=np.float64)
    return embedding.reshape(-1, embedding.shape[-1])


def check_generation(config: dict, output_dir: Path, n_chips: int) -> list[str]:
    """Verify the embedding outputs of one config; return its layer directory names."""
    if not (output_dir / ".embeddings_complete").exists():
        raise SmokeFailure(f"no .embeddings_complete marker in {output_dir}")

    # Cloud runs keep their footprint cache and manifest next to the strategies.
    layers = sorted(
        p.name for p in output_dir.iterdir() if p.is_dir() and not p.name.startswith("_")
    )
    is_cloud = "cloud_embedding" in config
    if is_cloud:
        expected = sorted(config["cloud_embedding"]["extraction_strategies"])
        if layers != expected:
            raise SmokeFailure(f"output dirs {layers} != cloud extraction strategies {expected}")
    elif not layers or not all(name.startswith("layer_") for name in layers):
        raise SmokeFailure(f"expected only layer_* output dirs in {output_dir}, found {layers}")

    for layer in layers:
        parquet_paths = sorted((output_dir / layer).glob("*_embedding.parquet"))
        if len(parquet_paths) != n_chips:
            raise SmokeFailure(
                f"{layer}: {len(parquet_paths)} embedding files for {n_chips} chips"
            )
        shapes, nan_fractions = set(), []
        for parquet_path in parquet_paths:
            embedding = read_embedding(parquet_path)
            shapes.add(embedding.shape)
            nan_fractions.append(float(np.isnan(embedding).mean()))
        all_nan_chips = sum(fraction == 1.0 for fraction in nan_fractions)
        logger.info(
            f"{output_dir.name}/{layer}: {n_chips} chips, (n_tokens, dim) = "
            f"{sorted(shapes)}, NaN fraction mean {np.mean(nan_fractions):.4f} "
            f"max {max(nan_fractions):.4f}, all-NaN chips {all_nan_chips}/{n_chips}"
        )
        if len(shapes) != 1:
            raise SmokeFailure(f"{layer}: chips disagree on embedding shape: {sorted(shapes)}")
        if is_cloud and all_nan_chips == n_chips:
            raise SmokeFailure(f"{layer}: every chip is entirely NaN (nothing read from store)")
        if not is_cloud and max(nan_fractions) > 0:
            raise SmokeFailure(f"{layer}: model embeddings contain NaN")
    return layers


def check_analysis(config: dict, stem: str, processed_dir: Path, layers: list[str]) -> None:
    """Verify the analysis outputs of one config."""
    if not (processed_dir / ".analysis_complete").exists():
        raise SmokeFailure(f"no .analysis_complete marker in {processed_dir}")
    for layer in layers:
        for strategy in config["embedding_extraction_strategies"]:
            # gelos.analysis.build_prefix: {config}_{strategy}_{layer}
            cache = processed_dir / layer / f"{stem}_{strategy}_{layer}_embeddings.npy"
            if not cache.exists():
                raise SmokeFailure(f"missing extracted embeddings {cache}")
            logger.info(f"{stem}/{layer}/{strategy}: extracted {np.load(cache).shape}")


def smoke_one(
    config_path: Path,
    raw_data_dir: Path,
    out_dir: Path,
    version: str,
    n_chips: int,
    analysis: bool,
) -> None:
    stem = config_path.stem
    config = yaml.safe_load(config_path.read_text())
    config["data_version"] = version
    config["experiment_name"] = f"{config['experiment_name']} (smoke)"

    smoke_config_path = out_dir / "configs" / f"{stem}.yaml"
    smoke_config_path.parent.mkdir(parents=True, exist_ok=True)
    smoke_config_path.write_text(yaml.safe_dump(config, sort_keys=False))

    interim_dir = out_dir / "interim"
    processed_dir = out_dir / "processed"
    # gelos' CLIs skip runs marked complete (generation does not forward
    # --overwrite), so clear this config's previous smoke outputs first.
    for stale in (interim_dir / version / stem, processed_dir / version / stem):
        if stale.exists():
            shutil.rmtree(stale)

    work_dir = prepare_work_dir(out_dir)
    common = ["--yaml-path", str(smoke_config_path), "--raw-data-dir", str(raw_data_dir)]
    run_module("gelos.generation", [*common, "--embedding-dir", str(interim_dir)], work_dir)
    layers = check_generation(config, interim_dir / version / stem, n_chips)

    if analysis:
        run_module(
            "gelos.analysis",
            [
                *common,
                "--embedding-dir",
                str(interim_dir),
                "--processed-data-dir",
                str(processed_dir),
                "--figures-base-dir",
                str(out_dir / "figures"),
            ],
            work_dir,
        )
        check_analysis(config, stem, processed_dir / version / stem, layers)


@app.command()
def smoke(
    configs: list[Path] = typer.Argument(..., help="Experiment YAML configs to smoke-test"),
    out_dir: Path = typer.Option(..., help="Scratch directory; every output is written here"),
    raw_data_dir: Path = typer.Option(
        Path(os.environ.get("RAW_PATH", "/app/data/raw")),
        help="Root directory for raw data (holds the source version)",
    ),
    source_version: str = typer.Option("v0.50.1-smoke", help="Data version to take chips from"),
    per_class: int = typer.Option(
        2, min=0, help="Chips per lulc class; 0 = every chip of the source version"
    ),
    analysis: bool = typer.Option(False, help="Also run gelos.analysis on the embeddings"),
):
    """Run experiment configs end to end on smoke data and check their outputs."""
    missing = [str(path) for path in configs if not path.is_file()]
    if missing:
        raise typer.BadParameter(f"config file(s) not found: {missing}")
    chip_trackers = {yaml.safe_load(path.read_text())["chip_tracker"] for path in configs}
    if len(chip_trackers) != 1:
        raise typer.BadParameter(f"configs disagree on chip_tracker: {sorted(chip_trackers)}")
    chip_tracker = chip_trackers.pop()

    out_dir = out_dir.resolve()
    source_root = raw_data_dir / source_version
    if per_class == 0:
        data_dir, version = raw_data_dir, source_version
        n_chips = count_chips(source_root, chip_tracker)
    else:
        data_dir, version = out_dir / "raw", f"{source_version}-{per_class}pc"
        n_chips = build_subset(source_root, data_dir / version, chip_tracker, per_class)
    if analysis and n_chips < MIN_CHIPS_FOR_ANALYSIS:
        raise typer.BadParameter(
            f"--analysis needs at least {MIN_CHIPS_FOR_ANALYSIS} chips (t-SNE perplexity and "
            f"kNN up to k=50), got {n_chips}; raise --per-class or pass --per-class 0"
        )

    results = {}
    for config_path in configs:
        logger.info(f"=== {config_path.stem} ({n_chips} chips of {version}) ===")
        try:
            smoke_one(config_path, data_dir, out_dir, version, n_chips, analysis)
            results[config_path.stem] = "PASS"
        except (SmokeFailure, OSError, KeyError, ValueError) as error:
            logger.error(f"{config_path.stem}: {error}")
            results[config_path.stem] = f"FAIL: {error}"

    typer.echo(f"\nSmoke summary ({n_chips} chips of {version}, analysis={analysis}):")
    for stem, status in results.items():
        typer.echo(f"  {stem}: {status}")
    if any(status != "PASS" for status in results.values()):
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
