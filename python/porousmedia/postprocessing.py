from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from skimage.morphology import skeletonize

from .preprocessing import prepare_singlephase_geometry, write_palabos_dat
from .vti import read_vti_array


@dataclass(frozen=True)
class SnapshotResult:
    file: Path
    wetting_saturation: float
    nonwetting_front: int


def _phase_masks(density: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    cleaned = np.asarray(density).copy()
    cleaned[(cleaned == 0.4) | (cleaned == -0.4)] = 0
    nonwetting = cleaned >= 1
    wetting = (cleaned < 1) & (cleaned > 0)
    return nonwetting, wetting


def _front_position(nonwetting: np.ndarray) -> int:
    occupied = np.any(nonwetting, axis=(1, 2))
    indices = np.flatnonzero(occupied)
    return int(indices[-1] + 1) if indices.size else 0


def shortest_skeleton_path(
    pore_volume: np.ndarray,
    *,
    spacing: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> tuple[float | None, np.ndarray]:
    """Return the shortest 26-neighbor path through a Lee-thinned 3-D skeleton."""
    pore = np.asarray(pore_volume, dtype=bool)
    if pore.ndim != 3:
        raise ValueError(f"expected a 3-D pore mask, got shape {pore.shape}")
    if len(spacing) != 3 or not np.isfinite(spacing).all() or min(spacing) <= 0:
        raise ValueError("spacing must contain three positive finite values")
    skel = skeletonize(pore, method="lee")
    points = np.argwhere(skel)
    if points.size == 0:
        return None, skel

    lookup = np.full(pore.shape, -1, dtype=np.int64)
    lookup[tuple(points.T)] = np.arange(points.shape[0])
    rows: list[int] = []
    columns: list[int] = []
    weights: list[float] = []
    for offset in np.ndindex(3, 3, 3):
        delta = np.asarray(offset, dtype=int) - 1
        if not np.any(delta) or tuple(delta) < (0, 0, 0):
            continue
        neighbor_points = points + delta
        valid = np.all((neighbor_points >= 0) & (neighbor_points < np.asarray(pore.shape)), axis=1)
        left = np.flatnonzero(valid)
        right = lookup[tuple(neighbor_points[valid].T)]
        connected = right >= 0
        left = left[connected]
        right = right[connected]
        distance = float(np.linalg.norm(delta * np.asarray(spacing)))
        rows.extend(left.tolist())
        columns.extend(right.tolist())
        weights.extend([distance] * len(left))
        rows.extend(right.tolist())
        columns.extend(left.tolist())
        weights.extend([distance] * len(left))

    starts = np.flatnonzero(points[:, 0] == 0)
    ends = np.flatnonzero(points[:, 0] == pore.shape[0] - 1)
    if starts.size == 0 or ends.size == 0:
        return None, skel
    source = len(points)
    rows.extend([source] * len(starts))
    columns.extend(starts.tolist())
    weights.extend([0.0] * len(starts))
    graph = coo_matrix((weights, (rows, columns)), shape=(source + 1, source + 1)).tocsr()
    distances = dijkstra(graph, directed=False, indices=source)
    length = float(np.min(distances[ends]))
    return (length if np.isfinite(length) else None), skel


def process_density_snapshots(
    directory: str | Path,
    *,
    output_csv: str | Path | None = None,
    write_fluid_geometries: bool = False,
    skeleton_at_breakthrough: bool = False,
    array_name: str = "Density",
) -> list[SnapshotResult]:
    """Port the active saturation/front/fluid-geometry portion of read_save_fluids.m."""
    folder = Path(directory)
    files = sorted(folder.glob("rho_f1*.vti"), key=lambda path: path.name)
    if not files:
        files = sorted(folder.glob("rho1_*.vti"), key=lambda path: path.name)
    if not files:
        raise FileNotFoundError(f"no rho_f1*.vti or rho1_*.vti snapshots found in {folder}")

    results: list[SnapshotResult] = []
    saturation: list[float] = []
    first_breakthrough = False

    for path in files:
        density = read_vti_array(path, array_name)
        if density.shape[0] <= 5:
            raise ValueError(f"{path} is too short to remove the source's 2+3 x-boundary slices")
        density = density[2:-3, :, :]
        nonwetting, wetting = _phase_masks(density)
        pore_count = int(
            np.count_nonzero((density != 0) & (density != 0.4) & (density != -0.4))
        )
        wetting_saturation = (
            1.0 - float(np.count_nonzero(density > 1)) / pore_count
            if pore_count
            else None
        )
        if wetting_saturation is None:
            raise ValueError(f"{path} contains no fluid voxels after boundary cropping")
        front = _front_position(nonwetting)
        result = SnapshotResult(path, wetting_saturation, front)
        results.append(result)
        saturation.append(wetting_saturation)

        if write_fluid_geometries:
            for label, mask in (("f1", nonwetting), ("f2", wetting)):
                matlab_data_order = np.transpose(mask.astype(np.uint8), (2, 1, 0))
                geometry = prepare_singlephase_geometry(
                    matlab_data_order,
                    trailing_blank_slices=3,
                )
                output = folder / f"lattice_{label}_forK_{len(results)}_.dat"
                write_palabos_dat(output, geometry)

        if skeleton_at_breakthrough and not first_breakthrough and front == density.shape[0]:
            length, _ = shortest_skeleton_path(nonwetting)
            if length is not None:
                with (folder / "breakthrough.csv").open("w", encoding="ascii", newline="\n") as stream:
                    stream.write(f"{length / density.shape[0]:.12g},{length:.12g}\n")
                first_breakthrough = True

    csv_path = Path(output_csv) if output_csv else folder / "Sw.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(csv_path, np.asarray(saturation, dtype=float)[None, :], delimiter=",", fmt="%.12g")
    return results


def save_density_slice_plot(
    density: np.ndarray,
    output: str | Path,
    *,
    axis: int = 0,
    index: int | None = None,
) -> Path:
    """Save a 2-D density slice using Matplotlib without requiring a display."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    volume = np.asarray(density)
    if volume.ndim != 3 or axis not in {0, 1, 2}:
        raise ValueError("density must be 3-D and axis must be 0, 1, or 2")
    slice_index = volume.shape[axis] // 2 if index is None else index
    if not 0 <= slice_index < volume.shape[axis]:
        raise IndexError(f"slice index {slice_index} is outside axis {axis}")
    plane = np.take(volume, slice_index, axis=axis)
    target = Path(output)
    target.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots()
    axes.imshow(plane.T, origin="lower", interpolation="nearest")
    axes.set_title(f"Density slice axis={axis}, index={slice_index}")
    figure.savefig(target, bbox_inches="tight")
    plt.close(figure)
    return target
