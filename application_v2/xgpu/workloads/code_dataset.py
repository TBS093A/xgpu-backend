"""Shared DRY helpers for code+data dataset workloads (``pytorch-ddp``, ``diloco``).

Both workloads run a user-supplied Python entrypoint from a sealed code dataset alongside an
optional sealed data dataset, preserving relative directory structure via ``folder_files`` and
``folder_inputs`` and supporting managed native Python environments via ``python_runtime``.
"""

from __future__ import annotations

import re

from sqlalchemy.orm import Session

from xgpu.catalog.models import Dataset
from xgpu.storage.base import Storage
from xgpu.workloads.base import WORK_IN, WorkloadError
from xgpu.workloads.inputs import folder_files, readable_dataset
from xgpu.workloads.python_runtime import check_python_version

CODE_DIR = f"{WORK_IN}/code"
DATA_DIR = f"{WORK_IN}/data"

_ENTRYPOINT = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9._-]{0,127}(/[A-Za-z0-9_][A-Za-z0-9._-]{0,127})*\.py$")


def validate_entrypoint(value: str) -> str:
    """Validate that ``entrypoint`` is a relative ``.py`` path inside the code dataset."""
    if not _ENTRYPOINT.match(value):
        raise ValueError("a .py file in the code folder (plain names, no '..')")
    return value


def validate_code_data_params(
    db: Session,
    user,
    *,
    code_dataset_id: int,
    data_dataset_id: int | None,
    python: str | None = None,
) -> None:
    """Verify Python runtime choice and read permissions on sealed code/data datasets."""
    check_python_version(python)
    readable_dataset(db, user, code_dataset_id)
    if data_dataset_id is not None:
        readable_dataset(db, user, data_dataset_id)


def resolve_code_data_datasets(
    db: Session,
    storage: Storage,
    *,
    code_dataset_id: int,
    entrypoint: str,
    data_dataset_id: int | None,
) -> dict:
    """Freeze relative file lists for the code dataset (verifying ``entrypoint``) and optional data dataset."""
    code = db.get(Dataset, code_dataset_id)
    files = folder_files(storage, code.storage_prefix, "code dataset")
    if entrypoint not in files:
        raise WorkloadError(f"The code dataset has no {entrypoint}")
    resolved: dict = {"_code_prefix": code.storage_prefix, "_code_files": files}
    if data_dataset_id is not None:
        data = db.get(Dataset, data_dataset_id)
        data_files = folder_files(storage, data.storage_prefix, "data dataset")
        resolved |= {"_data_prefix": data.storage_prefix, "_data_files": data_files}
    return resolved
