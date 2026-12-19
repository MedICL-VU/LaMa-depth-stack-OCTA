"""Volume I/O with explicit preservation of `(B,Z,W)` array order."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import tifffile


def load_volume(path: Path) -> np.ndarray:
    suffix = path.suffix.lower()
    if suffix == ".npy":
        volume = np.load(path)
    elif suffix in {".tif", ".tiff"}:
        volume = tifffile.imread(path)
    else:
        raise ValueError(f"Unsupported volume format `{path.suffix}` for {path}.")
    volume = np.asarray(volume)
    if volume.ndim != 3:
        raise ValueError(f"Expected `(B,Z,W)` volume at {path}, got {volume.shape}.")
    return volume


def cast_volume(volume: np.ndarray, dtype: np.dtype) -> np.ndarray:
    """Convert intensities for storage, rounding and clipping integer outputs."""

    output = np.asarray(volume)
    target = np.dtype(dtype)
    if output.dtype == target:
        return output
    if np.issubdtype(target, np.integer):
        limits = np.iinfo(target)
        rounded = np.rint(output)
        if target.itemsize >= 4:
            # Wide integer maxima can round up when represented as floats.
            above = rounded >= limits.max
            result = np.clip(
                np.where(above, 0, rounded), limits.min, limits.max
            ).astype(target)
            result[above] = limits.max
            return result
        return np.clip(rounded, limits.min, limits.max).astype(target)
    return output.astype(target)


def save_volume(
    path: Path, volume: np.ndarray, *, dtype: np.dtype | None = None
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    output = np.asarray(volume) if dtype is None else cast_volume(volume, dtype)
    if path.suffix.lower() == ".npy":
        np.save(path, output)
    elif path.suffix.lower() in {".tif", ".tiff"}:
        tifffile.imwrite(path, output)
    else:
        raise ValueError(f"Unsupported output format `{path.suffix}` for {path}.")
