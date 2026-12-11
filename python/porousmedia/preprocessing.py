from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy import ndimage

from .io import load_tiff_stack, matlab_f_order_values


def _interface_labels(
    data: np.ndarray,
    *,
    invert_binary: bool = False,
) -> np.ndarray:
    """Mark solid voxels touching pore voxels using the source's periodic rolls."""
    volume = np.asarray(data)
    if volume.ndim != 3 or any(size == 0 for size in volume.shape) or volume.shape[2] < 2:
        raise ValueError("geometry input must be 3-D with at least two slices")
    if not np.issubdtype(volume.dtype, np.number) or np.iscomplexobj(volume):
        raise TypeError(f"geometry input must be real and numeric, got {volume.dtype}")
    if not np.isfinite(volume).all():
        raise ValueError("geometry input contains NaN or infinite values")

    solid = volume == 0 if invert_binary else volume > 0
    labels = np.zeros(volume.shape, dtype=np.uint8)
    depth = volume.shape[2]

    for z in range(depth):
        center = solid[:, :, z]
        touches_pore = np.zeros(center.shape, dtype=bool)
        dz_values = (0, 1) if z == 0 else ((0, -1) if z == depth - 1 else (-1, 0, 1))
        for dz in dz_values:
            neighbor_z = min(max(z + dz, 0), depth - 1)
            neighbor = solid[:, :, neighbor_z]
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dz == 0 and dy == 0 and dx == 0:
                        continue
                    if dz == -1 and dy == 0 and dx == 0:
                        # The MATLAB source uses two subscripts for 3-D neighbor arrays.
                        continue
                    # The MATLAB circshift calls wrap at the in-plane boundaries.
                    rolled = np.roll(neighbor, shift=(dy, dx), axis=(0, 1))
                    touches_pore |= ~rolled
        labels[:, :, z] = np.where(center, np.where(touches_pore, 1, 2), 0)
    return labels


def prepare_multiphase_geometry(data: np.ndarray, *, mesh: bool = False) -> np.ndarray:
    """Port mat2dat_4lbm: label solids, then add inlet/outlet and optional mesh layers."""
    labels = _interface_labels(data)
    layers = [np.zeros_like(labels[:, :, 0]), np.zeros_like(labels[:, :, 0])]
    layers.extend(labels[:, :, z] for z in range(labels.shape[2]))
    if mesh:
        rows, columns = labels.shape[:2]
        checker = (np.add.outer(np.arange(rows), np.arange(columns)) % 2 == 0).astype(np.uint8)
        layers.append(checker * 4)
    layers.extend([np.zeros_like(labels[:, :, 0]), np.zeros_like(labels[:, :, 0])])
    return np.stack(layers, axis=0)


def prepare_singlephase_geometry(
    data: np.ndarray,
    *,
    fast: bool = False,
    trailing_blank_slices: int = 0,
) -> np.ndarray:
    """Port mat2dat_4lbm_singlephase's labeled and direct-write modes."""
    volume = np.asarray(data)
    if volume.ndim != 3:
        raise ValueError(f"expected a 3-D volume, got shape {volume.shape}")
    if any(size == 0 for size in volume.shape):
        raise ValueError("volume dimensions must be non-zero")
    if not np.issubdtype(volume.dtype, np.number) or np.iscomplexobj(volume):
        raise TypeError(f"volume must be real and numeric, got {volume.dtype}")
    if not np.isfinite(volume).all():
        raise ValueError("volume contains NaN or infinite values")
    if fast:
        return np.moveaxis(volume, 2, 0).copy()
    if trailing_blank_slices < 0:
        raise ValueError("trailing_blank_slices cannot be negative")
    labels = _interface_labels(volume)
    blank = np.zeros(labels.shape[:2], dtype=np.uint8)
    if trailing_blank_slices:
        layers = np.concatenate(
            (np.moveaxis(labels, 2, 0), np.repeat(blank[None, :, :], trailing_blank_slices, axis=0)),
            axis=0,
        )
        return layers
    return np.moveaxis(labels, 2, 0)


def write_palabos_dat(path: str | Path, geometry: np.ndarray) -> Path:
    """Write one MATLAB-compatible column-major 2-D plane per Palabos x-slice."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    volume = np.asarray(geometry)
    if volume.ndim != 3:
        raise ValueError(f"expected a 3-D geometry, got shape {volume.shape}")
    if not np.issubdtype(volume.dtype, np.number) or np.iscomplexobj(volume):
        raise TypeError(f"geometry must be real and numeric, got {volume.dtype}")
    if not np.isfinite(volume).all():
        raise ValueError("geometry contains NaN or infinite values")

    with target.open("w", encoding="ascii", newline="\n") as stream:
        for layer in range(volume.shape[0]):
            values = matlab_f_order_values(volume[layer, :, :])
            for value in values:
                stream.write(f"{int(value)}\n")
    return target


def prepare_tiff_geometry(
    directory: str | Path,
    output: str | Path,
    *,
    pattern: str = "*.tif",
    solid_if_zero: bool = True,
) -> np.ndarray:
    """Port createDAT's TIFF-stack conversion and write its .dat file."""
    stack = load_tiff_stack(directory, pattern)
    geometry = _interface_labels(stack, invert_binary=solid_if_zero)
    blank = np.zeros(geometry.shape[:2], dtype=np.uint8)
    geometry = np.concatenate(
        (
            np.repeat(blank[None, :, :], 2, axis=0),
            np.moveaxis(geometry, 2, 0),
            np.repeat(blank[None, :, :], 2, axis=0),
        ),
        axis=0,
    )
    write_palabos_dat(output, geometry)
    return geometry


def remove_isolated_pores(
    volume: np.ndarray,
    connectivity: int = 6,
) -> tuple[np.ndarray, float, float]:
    """Keep the largest connected pore component, matching eliminate_isolatedRegions."""
    source = np.asarray(volume)
    if source.ndim != 3:
        raise ValueError(f"expected a 3-D volume, got shape {source.shape}")
    if any(size == 0 for size in source.shape):
        raise ValueError("volume dimensions must be non-zero")
    if not np.issubdtype(source.dtype, np.number) or np.iscomplexobj(source):
        raise TypeError(f"volume must be real and numeric, got {source.dtype}")
    if not np.isfinite(source).all():
        raise ValueError("volume contains NaN or infinite values")
    if connectivity not in {6, 18, 26}:
        raise ValueError("connectivity must be one of 6, 18, or 26")

    offsets = np.indices((3, 3, 3)) - 1
    neighbor_count = np.abs(offsets).sum(axis=0)
    structure = neighbor_count <= {6: 1, 18: 2, 26: 3}[connectivity]
    pores = source == 0
    components, count = ndimage.label(pores, structure=structure)
    before = float(np.count_nonzero(pores) / source.size)
    if count == 0:
        return source.copy(), before, before

    sizes = np.bincount(components.ravel())
    sizes[0] = 0
    largest = int(np.argmax(sizes))
    cleaned = source.copy()
    cleaned[pores & (components != largest)] = 1
    after = float(np.count_nonzero(cleaned == 0) / source.size)
    return cleaned, before, after
