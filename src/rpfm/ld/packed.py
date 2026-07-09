from __future__ import annotations

import os
from pathlib import Path

import numpy as np


def packed_length(n_variants: int) -> int:
    """Return the number of values in a row-major packed upper triangle."""

    if n_variants <= 0:
        raise ValueError("n_variants must be positive")
    return n_variants * (n_variants + 1) // 2


def pack_upper_triangle(matrix: np.ndarray) -> np.ndarray:
    """Pack a square float64 matrix in NumPy row-major upper-triangle order."""

    values = np.asarray(matrix, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] == 0 or values.shape[0] != values.shape[1]:
        raise ValueError("matrix must be nonempty and square")
    if not np.isfinite(values).all():
        raise ValueError("matrix contains non-finite values")
    rows, columns = np.triu_indices(values.shape[0])
    return np.ascontiguousarray(values[rows, columns], dtype=np.float64)


def unpack_upper_triangle(packed: np.ndarray, n_variants: int) -> np.ndarray:
    """Reconstruct an exactly symmetric float64 matrix from packed values."""

    values = np.asarray(packed, dtype=np.float64)
    if values.ndim != 1 or values.size != packed_length(n_variants):
        raise ValueError(
            f"packed vector has length {values.size}; expected {packed_length(n_variants)}"
        )
    if not np.isfinite(values).all():
        raise ValueError("packed vector contains non-finite values")
    matrix = np.empty((n_variants, n_variants), dtype=np.float64)
    rows, columns = np.triu_indices(n_variants)
    matrix[rows, columns] = values
    matrix[columns, rows] = values
    return matrix


def save_packed_upper(path: str | Path, matrix: np.ndarray) -> Path:
    """Atomically save packed float64 values as an uncompressed NPY file."""

    destination = Path(path)
    if destination.exists():
        raise FileExistsError(f"refusing to overwrite packed LD: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(f"{destination}.partial")
    temporary.unlink(missing_ok=True)
    try:
        with temporary.open("wb") as handle:
            np.save(handle, pack_upper_triangle(matrix), allow_pickle=False)
        os.replace(temporary, destination)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return destination


def load_packed_upper(path: str | Path, n_variants: int) -> np.ndarray:
    """Load a packed NPY file and reconstruct the symmetric matrix."""

    source = Path(path)
    with source.open("rb") as handle:
        packed = np.load(handle, allow_pickle=False)
    if packed.dtype != np.dtype("float64"):
        raise ValueError(f"packed LD must be float64, found {packed.dtype}")
    return unpack_upper_triangle(packed, n_variants)
