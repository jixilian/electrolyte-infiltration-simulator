from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
from scipy.io import loadmat


def load_volume(
    path: str | Path,
    *,
    shape: tuple[int, int, int] | None = None,
    dtype: str = "uint8",
    variable: str | None = None,
) -> np.ndarray:
    """Load a 3-D volume, retaining MATLAB's axis order for raw and MAT data."""
    source = Path(path)
    suffix = source.suffix.lower()

    if suffix == ".npy":
        volume = np.load(source, allow_pickle=False)
    elif suffix == ".mat":
        contents = loadmat(source)
        candidates = {
            key: value
            for key, value in contents.items()
            if not key.startswith("__") and isinstance(value, np.ndarray) and value.ndim == 3
        }
        if variable is None:
            if len(candidates) != 1:
                raise ValueError(
                    f"{source} contains {len(candidates)} 3-D arrays; specify --variable"
                )
            variable, volume = next(iter(candidates.items()))
        else:
            try:
                volume = candidates[variable]
            except KeyError as exc:
                raise ValueError(f"{variable!r} is not a 3-D array in {source}") from exc
    elif suffix in {".raw", ".bin"}:
        if shape is None:
            raise ValueError("raw input requires an explicit three-dimensional --shape")
        volume = np.fromfile(source, dtype=np.dtype(dtype))
        expected = int(np.prod(shape))
        if volume.size != expected:
            raise ValueError(f"{source} contains {volume.size} values; expected {expected}")
        volume = volume.reshape(shape, order="F")
    elif suffix in {".tif", ".tiff"}:
        with Image.open(source) as image:
            volume = np.asarray(image)
    else:
        raise ValueError(f"unsupported volume format: {source.suffix}")

    if volume.ndim != 3:
        raise ValueError(f"expected a 3-D volume, got shape {volume.shape}")
    if not np.issubdtype(volume.dtype, np.number) or np.iscomplexobj(volume):
        raise TypeError(f"volume must be real and numeric, got {volume.dtype}")
    if not np.isfinite(volume).all():
        raise ValueError("volume contains NaN or infinite values")
    return np.asarray(volume)


def load_tiff_stack(directory: str | Path, pattern: str = "*.tif") -> np.ndarray:
    """Load TIFF slices in the lexical order used by MATLAB's dir listing."""
    files = sorted(Path(directory).glob(pattern), key=lambda path: path.name)
    if not files:
        raise FileNotFoundError(f"no TIFF files matching {pattern!r} in {directory}")

    slices: list[np.ndarray] = []
    reference_shape: tuple[int, ...] | None = None
    for path in files:
        with Image.open(path) as image:
            image_data = np.asarray(image)
        if image_data.ndim != 2:
            raise ValueError(f"{path} is not a grayscale 2-D TIFF slice")
        if reference_shape is None:
            reference_shape = image_data.shape
        elif image_data.shape != reference_shape:
            raise ValueError(f"{path} has shape {image_data.shape}, expected {reference_shape}")
        slices.append(image_data)
    return np.stack(slices, axis=2)


def matlab_f_order_values(array: np.ndarray) -> np.ndarray:
    """Return a flattened view with MATLAB's column-major traversal order."""
    return np.asarray(array).ravel(order="F")
