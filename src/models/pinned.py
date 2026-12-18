"""The pinned serving model (`configs/model.yaml` `serving.pinned`).

Without a pin, scoring and the agent load the latest MLflow training run for the
primary horizon, so the next `make train` silently changes the model behind every
prediction. A fresh test period is meaningful only if the model scored on it was
fixed before its data existed (docs/adr/0008-fresh-test-preregistration-and-look-counting.md),
so `serving.pinned` names one folder under `frozen_runs/`:

- an MLflow run, copied out of the store (`frozen_spec.json`, `SHA256SUMS`); the
  folder name is the run id, and the run-id paths (`make score-fleet`, the agent's
  thresholds, `make agent-fleet`, `make agent-pit`) load that run;
- a stacked scorer (`stack.json`, `CHECKSUMS.sha256`; `load_stacked_two_stage`),
  which the run-id paths cannot load: they refuse and say to pass `--model-dir`.

Either way the folder's checksum file fixes every file, which is what
pre-registration hashes (`scripts/preregister_fresh_test.py`).

Precedence where a run id is needed: an explicit argument, then the pin, then the
latest run (with a warning, since that is the unpinned behaviour).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from src.logging_config import get_logger

logger = get_logger(__name__)

PinnedKind = Literal["mlflow_run", "stack"]
CHECKSUM_FILES = ("SHA256SUMS", "CHECKSUMS.sha256")


class PinnedModelError(RuntimeError):
    """The pin is unusable: missing folder, unknown layout, or a checksum mismatch."""


@dataclass(frozen=True)
class PinnedModel:
    path: Path
    kind: PinnedKind
    checksums_file: Path

    @property
    def run_id(self) -> str | None:
        """The MLflow run id, for an MLflow-run folder."""
        return self.path.name if self.kind == "mlflow_run" else None


def describe_pinned(path: str | Path) -> PinnedModel:
    """The pinned folder's layout, without verifying it."""
    folder = Path(path)
    if not folder.is_dir():
        raise PinnedModelError(f"serving.pinned: {folder} is not a folder")
    checksums = next((folder / n for n in CHECKSUM_FILES if (folder / n).exists()), None)
    if checksums is None:
        raise PinnedModelError(f"serving.pinned: {folder} has no {' or '.join(CHECKSUM_FILES)}")
    if (folder / "stack.json").exists():
        kind: PinnedKind = "stack"
    elif (folder / "frozen_spec.json").exists():
        kind = "mlflow_run"
    else:
        raise PinnedModelError(
            f"serving.pinned: {folder} is neither a stacked scorer (stack.json) nor an "
            "MLflow run (frozen_spec.json)"
        )
    return PinnedModel(folder, kind, checksums)


def pinned_model(model_config: dict[str, Any]) -> PinnedModel | None:
    """`serving.pinned` from `configs/model.yaml`, or None when unset."""
    value = (model_config.get("serving") or {}).get("pinned")
    return describe_pinned(value) if value else None


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_pinned(pinned: PinnedModel) -> dict[str, str]:
    """Every file of the folder against its checksum file: `{relative path: sha256}`.
    Raises on a mismatch, on a listed file that is missing, and on a file present but
    not listed (an unlisted file could change what loads)."""
    listed: dict[str, str] = {}
    for line in pinned.checksums_file.read_text().splitlines():
        if not line.strip():
            continue
        digest, name = line.split(maxsplit=1)
        listed[name.strip().removeprefix("./")] = digest
    present = {
        p.relative_to(pinned.path).as_posix()
        for p in pinned.path.rglob("*")
        if p.is_file() and p != pinned.checksums_file
    }
    problems = [f"missing: {n}" for n in sorted(set(listed) - present)]
    problems += [f"not in {pinned.checksums_file.name}: {n}" for n in sorted(present - set(listed))]
    hashes: dict[str, str] = {}
    for name in sorted(present & set(listed)):
        actual = sha256_file(pinned.path / name)
        if actual != listed[name]:
            problems.append(f"checksum mismatch: {name}")
        hashes[name] = actual
    if problems:
        raise PinnedModelError(f"{pinned.path} fails verification: " + "; ".join(problems))
    return hashes


def resolve_serving_run_id(
    experiment_name: str,
    horizon_days: int,
    *,
    model_config: dict[str, Any],
    run_id: str | None = None,
) -> str:
    """The MLflow run to serve: `run_id` if given, else the pinned run (at the primary
    horizon), else the latest training run for `horizon_days` (logged as unpinned)."""
    if run_id:
        return run_id
    pinned = pinned_model(model_config)
    # The pin is a model of the primary horizon; another horizon has its own runs.
    if pinned is not None and horizon_days == model_config.get("primary_horizon_days"):
        if pinned.run_id is None:
            raise PinnedModelError(
                f"serving.pinned is the stacked scorer {pinned.path}, which has no MLflow run: "
                f"pass it as --model-dir {pinned.path}, or pin an MLflow run folder"
            )
        return pinned.run_id
    from src.models.trained_thresholds import latest_run_id_for_horizon

    latest = latest_run_id_for_horizon(experiment_name, horizon_days)
    logger.warning(
        "serving_model_not_pinned_using_latest_run",
        run_id=latest,
        horizon_days=horizon_days,
        hint="set configs/model.yaml serving.pinned to fix the model",
    )
    return latest
