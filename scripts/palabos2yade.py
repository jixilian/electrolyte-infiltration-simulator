#!/usr/bin/env python3
"""
3_palabos2yade.py -- Reverse-engineer a segmented Palabos .dat geometry into a
sphere list (x, y, z, radius) and visualize it interactively.

This is the inverse companion of ``2_yade2palabos.py``:

    particles.csv --(2_yade2palabos.py)--> geometry.dat --(this script)--> particles.csv

Overview
--------
1. Read the segmented .dat file (labels 0 = pore, 1 = solid next to pore,
   2 = interior solid) into a 3-D array ``labels[x, y, z]``. Voxel size and
   grid origin are read from the ``<file>.dat.info`` sidecar written by
   ``2_yade2palabos.py`` when it exists.
2. Fit spheres to the solid phase (labels 1 and 2) and write them as
   ``x,y,z,radius`` rows, the same CSV layout that ``1_gen_particle.py``
   exports and ``2_yade2palabos.py`` reads.
3. Voxelize the fitted spheres again on the same grid and report how faithful
   the reconstruction is (solid-phase IoU, false pore / false solid voxels,
   porosity before and after, agreement of labels 0/1/2).
4. Build an interactive 3-D figure: plotly (HTML file, opens in a browser) or
   matplotlib (window with a slice slider).

Two fitting methods (``--method``)
---------------------------------
``packing`` (default): one sphere per particle
    For .dat files made from a sphere packing (YADE -> 2_yade2palabos.py).

    a. ``dist = EDT(solid)``: distance of every solid voxel centre to the
       nearest pore voxel centre (the grid is padded with pore, so the box
       faces count as particle surfaces).
    b. Seeds: plateaus of local maxima of ``dist`` (26-connected). A seed that
       lies inside the inscribed ball of a stronger seed is merged into it, so
       each particle keeps one seed. Seeds with ``dist < --min-radius`` are
       ignored.
    c. Every solid voxel x is assigned to the seed k (centre c_k, inscribed
       radius R_k = dist at the seed) with the smallest power distance
       ``|x - c_k|^2 - R_k^2``, among seeds of the same connected solid piece.
       For two overlapping spheres the dividing surface of this (Laguerre)
       partition is the plane through their intersection circle, so touching
       and overlapping particles are split where they meet.
    d. For each region, the sphere centre is a least-squares (algebraic) sphere
       fit to the pore-facing surface: the midpoints between each region voxel
       and each face-neighbouring pore voxel. Faces cut by other particles or
       by the box carry no such points, so they do not bias the centre. The
       centre is not restricted to voxel centres.
    e. The radius is the middle of the interval allowed by the data: larger
       than the farthest pore-facing region voxel centre and smaller than the
       nearest pore voxel centre (centre-in-sphere test of 2_yade2palabos.py).

    With voxels of size h, the centre and radius are known only to a fraction
    of h: e.g. a sphere of radius 4 h centred on a voxel corner gives
    r = 3.968 h (the data allow any r in [3.84 h, 4.09 h)). Particles that
    overlap by more than their radius are merged into one sphere.

``cover``: many spheres that reproduce any solid shape
    For geometries that are not sphere packings (e.g. ``porous_demo_64_64_64.dat``,
    a thresholded Gaussian random field). Greedy maximal-ball cover:

    * each solid voxel ``c`` defines a ball centred at its centre with radius
      ``dist[c] + radius_offset`` (default offset -1e-3 voxel), which contains
      no pore voxel centre;
    * pass 1 visits the local maxima of ``dist`` from the largest radius down
      and accepts a ball when it covers at least ``max(1, min_gain * volume)``
      solid voxels not yet covered;
    * pass 2 (unless ``--no-fill``) gives every solid voxel still uncovered its
      own ball, so the solid is reproduced exactly, at the cost of many small
      spheres.

A .dat file stores voxels, not spheres: both methods give spheres that
reproduce the voxels, which equal the original spheres only within voxel
resolution. The reconstruction statistics printed at the end show the fit
quality.

Input .dat layout
-----------------
A flat sequence of nx * ny * nz integers separated by any whitespace (normally
one value per line). Lines that start with ``#`` are ignored. The grid size is
not stored in the file. It is taken from ``--shape NX NY NZ``, otherwise from
a file name ending in ``_<nx>_<ny>_<nz>.dat``, otherwise from a cube root of
the value count.

x is always the slowest index (one x-slice after another). The order *within*
an x-slice is selected with ``--slice-order``:

    C  (default) z fastest:  n = z + nz * (y + ny * x)
       Palabos's native order, as written by 2_yade2palabos.py and as read by
       ``plb_ifstream >> MultiScalarField3D<int>``.
    F  y fastest:            n = y + ny * (z + nz * x)
       MATLAB column-major order of each slice, as written by
       porousmedia.preprocessing.write_palabos_dat (used by
       make_demo_geometry.py).

For a random geometry such as the demo the two orders differ only by a swap of
the y and z axes. For a real structure, choose the order that wrote the file.

Output CSV
----------
Header ``x,y,z,radius`` then one sphere per row, in physical units:

    centre = origin + (index + 0.5) * voxel_size      (voxel-centre convention
    radius = r_voxels * voxel_size                     of 2_yade2palabos.py)

``voxel_size`` and ``origin`` (lower corner of voxel 0,0,0) come from, in
order of priority: ``--voxel-size`` / ``--origin``; the ``voxel_size:`` and
``origin ...:`` lines of ``<file>.dat.info``; 1 and (0, 0, 0), i.e. voxel
units. Rows are sorted by decreasing radius.

Neighbourhood for labels 1 / 2 in the check
-------------------------------------------
When the spheres are voxelized again, labels 1 / 2 are recomputed with the
defaults of 2_yade2palabos.py: 26-connectivity, periodic in y and z, solid
beyond the x faces. Change them with ``--connectivity``, ``--periodic`` and
``--outside``.

Usage
-----
    python3 3_palabos2yade.py input/particles_26_26_26.dat --show
    python3 3_palabos2yade.py input/porous_demo_64_64_64.dat --method cover --slice-order F
    python3 3_palabos2yade.py geom.dat --shape 200 120 120 --voxel-size 0.5 \\
        --origin 0 0 0 --backend matplotlib --show

Run with ``--help`` for all options.

Requirements
------------
numpy and scipy (required); plotly and/or matplotlib (only for the figure).
Install with ``pip install -r requirements_palabos2yade.txt``.
"""

from __future__ import annotations

import argparse
import math
import os
import re
import sys
import time
import shutil
import subprocess
import webbrowser
from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi

PORE = 0
WALL = 1        # solid with at least one pore neighbour
INTERIOR = 2    # solid with no pore neighbour


# --------------------------------------------------------------------------- #
# Reading the .dat file
# --------------------------------------------------------------------------- #

def infer_shape(path: str, n_values: int) -> tuple[int, int, int]:
    """Guess the grid dimensions (nx, ny, nz) of a .dat file.

    The file name is tried first (``..._<nx>_<ny>_<nz>.dat``), then a perfect
    cube root of the value count.

    Parameters
    ----------
    path : str
        .dat file path.
    n_values : int
        Number of values read from the file.

    Returns
    -------
    tuple of int
        (nx, ny, nz).

    Raises
    ------
    ValueError
        If neither method gives dimensions consistent with ``n_values``.
    """
    match = re.search(r"_(\d+)_(\d+)_(\d+)\.[^./\\]+$", os.path.basename(path))
    if match:
        shape = tuple(int(g) for g in match.groups())
        if math.prod(shape) == n_values:
            return shape  # type: ignore[return-value]
    side = round(n_values ** (1.0 / 3.0))
    for s in (side - 1, side, side + 1):
        if s > 0 and s ** 3 == n_values:
            return (s, s, s)
    raise ValueError(
        f"cannot infer the grid size of {path} ({n_values} values): "
        "pass --shape NX NY NZ"
    )


def read_info(dat_path: str) -> dict:
    """Read voxel size and origin from the ``<dat>.info`` sidecar of 2_yade2palabos.py.

    Recognised lines (``#`` prefix optional)::

        voxel_size: 0.0005 um ...
        origin (lower corner of voxel 0,0,0, um): -0.002 -0.002 0.0078

    Returns
    -------
    dict
        Keys 'path', and 'voxel_size' and/or 'origin' when found; empty if
        there is no sidecar.
    """
    path = dat_path + ".info"
    if not os.path.isfile(path):
        return {}
    info = {"path": path}
    num = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            key, _, value = line.lstrip("# ").partition(":")
            if not value:
                continue
            values = [float(v) for v in re.findall(num, value)]
            if key.strip() == "voxel_size" and values:
                info["voxel_size"] = values[0]
            elif key.strip().startswith("origin") and len(values) >= 3:
                info["origin"] = tuple(values[:3])
    return info


def read_palabos_dat(path: str, shape: tuple[int, int, int] | None = None,
                     slice_order: str = "C") -> np.ndarray:
    """Read a segmented Palabos .dat file into a ``labels[x, y, z]`` array.

    Parameters
    ----------
    path : str
        .dat file: whitespace-separated integers, ``#`` comment lines allowed.
    shape : (nx, ny, nz), optional
        Grid dimensions. Inferred with :func:`infer_shape` when omitted.
    slice_order : {'C', 'F'}
        Order within each x-slice: 'C' z fastest (Palabos native), 'F' y fastest
        (MATLAB column-major). x is the slowest index in both cases.

    Returns
    -------
    ndarray of uint8, shape (nx, ny, nz)

    Raises
    ------
    ValueError
        On a wrong value count, a non-integer token or labels outside {0, 1, 2}.
    """
    with open(path, "r", encoding="ascii", errors="replace") as fh:
        text = fh.read()
    if "#" in text:
        text = "\n".join(ln for ln in text.splitlines() if not ln.lstrip().startswith("#"))

    tokens_expected = len(text.split()) if len(text) < 50_000_000 else None
    values = np.fromstring(text, dtype=np.int64, sep=" ")  # fast whitespace parser
    if tokens_expected is not None and values.size != tokens_expected:
        raise ValueError(f"{path}: non-integer value near token {values.size + 1}")

    if shape is None:
        shape = infer_shape(path, values.size)
    nx, ny, nz = shape
    if values.size != nx * ny * nz:
        raise ValueError(
            f"{path}: {values.size} values, expected {nx * ny * nz} for shape {shape}"
        )
    bad = np.setdiff1d(np.unique(values), (PORE, WALL, INTERIOR))
    if bad.size:
        raise ValueError(f"{path}: unexpected label values {bad.tolist()} (expected 0, 1, 2)")

    values = values.astype(np.uint8)
    if slice_order == "C":
        return values.reshape(nx, ny, nz)
    if slice_order == "F":
        return np.ascontiguousarray(values.reshape(nx, nz, ny).transpose(0, 2, 1))
    raise ValueError("slice_order must be 'C' or 'F'")


# --------------------------------------------------------------------------- #
# Sphere fitting
# --------------------------------------------------------------------------- #

@dataclass
class FitResult:
    """Spheres fitted to a solid mask, in voxel units.

    Attributes
    ----------
    centers : ndarray of float, shape (N, 3)
        Sphere centres in index coordinates: voxel (i, j, k) has its centre at
        (i, j, k), so a centre on a voxel corner has half-integer coordinates.
        The physical centre is ``origin + (index + 0.5) * voxel_size``.
    radii : ndarray of float, shape (N,)
        Radii in voxels.
    n_pass1, n_pass2 : int
        cover: spheres accepted in the medial-axis pass and in the fill pass.
        packing: number of particles, and 0.
    """
    centers: np.ndarray
    radii: np.ndarray
    n_pass1: int
    n_pass2: int


class _BallStencil:
    """Cached squared distances of voxel offsets, used to cut balls out of the grid."""

    def __init__(self, max_radius: float):
        """Precompute offsets up to ``ceil(max_radius)`` voxels from the centre."""
        self.R = max(1, int(math.ceil(max_radius)))
        o = np.arange(-self.R, self.R + 1)
        self.d2 = o[:, None, None] ** 2 + o[None, :, None] ** 2 + o[None, None, :] ** 2

    def window(self, center, radius: float, shape):
        """Return (grid slices, ball mask) for a ball clipped to the grid.

        A voxel belongs to the ball when its centre satisfies
        ``|v - c|^2 <= radius^2`` (closed ball, as in 2_yade2palabos.py).
        """
        r = int(math.floor(radius))
        grid_sl, sten_sl = [], []
        for c, n in zip(center, shape):
            lo, hi = max(c - r, 0), min(c + r + 1, n)
            grid_sl.append(slice(lo, hi))
            sten_sl.append(slice(lo - c + self.R, hi - c + self.R))
        mask = self.d2[tuple(sten_sl)] <= radius * radius
        return tuple(grid_sl), mask


def fit_spheres(solid: np.ndarray, *, min_gain: float = 0.2, min_radius: float = 0.0,
                radius_offset: float = -1e-3, clip_to_box: bool = False,
                fill_remaining: bool = True, verbose: bool = True) -> FitResult:
    """Cover a solid mask with spheres by a greedy maximal-ball algorithm.

    See the module docstring for the algorithm. All lengths are in voxels.

    Parameters
    ----------
    solid : ndarray of bool, shape (nx, ny, nz)
        True for solid voxels.
    min_gain : float
        Pass-1 acceptance threshold: a ball must cover at least
        ``max(1, min_gain * ball_volume)`` solid voxels not yet covered.
        0 accepts any ball that adds a voxel (more spheres, less overlap
        control); values near 1 give fewer, less overlapping spheres and leave
        more work to pass 2.
    min_radius : float
        Balls with a smaller radius are discarded.
    radius_offset : float
        Added to the distance transform to get the ball radius. Must be < 0 so
        that the ball excludes the nearest pore voxel centre. Use about -0.5 for
        spheres whose surface lies halfway between solid and pore voxel
        centres (smoother, but under-covers the solid on re-voxelization).
    clip_to_box : bool
        Limit radii so that no sphere crosses the faces of the grid box.
    fill_remaining : bool
        Run pass 2, which covers every solid voxel left uncovered.
    verbose : bool
        Print progress.

    Returns
    -------
    FitResult
    """
    if radius_offset >= 0:
        raise ValueError("radius_offset must be negative")
    shape = solid.shape
    if not solid.any():
        return FitResult(np.zeros((0, 3), int), np.zeros(0), 0, 0)

    if (~solid).any():
        dist = ndi.distance_transform_edt(solid)
    else:  # no pore at all: only the box limits the balls
        dist = np.full(shape, np.inf)
        clip_to_box = True
    radius = np.where(solid, dist + radius_offset, 0.0)

    if clip_to_box:
        # distance from a voxel centre (i + 0.5) to the nearest box face
        to_face = np.minimum.reduce(np.meshgrid(
            *[np.minimum(np.arange(n) + 0.5, n - np.arange(n) - 0.5) for n in shape],
            indexing="ij"))
        radius = np.minimum(radius, to_face)

    stencil = _BallStencil(float(radius.max()))
    uncovered = solid.copy()
    centers: list[tuple[int, int, int]] = []
    radii: list[float] = []

    def run_pass(cand_mask: np.ndarray, gain_fraction: float) -> int:
        idx = np.flatnonzero(cand_mask & (radius >= max(min_radius, 1e-9)))
        idx = idx[np.argsort(-radius.ravel()[idx], kind="stable")]
        accepted = 0
        for flat in idx:
            c = np.unravel_index(flat, shape)
            r = float(radius[c])
            sl, mask = stencil.window(c, r, shape)
            sub = uncovered[sl]
            gain = np.count_nonzero(sub[mask])
            if gain and gain >= gain_fraction * np.count_nonzero(mask):
                sub[mask] = False
                centers.append(tuple(int(v) for v in c))
                radii.append(r)
                accepted += 1
        return accepted

    t0 = time.time()
    # Pass 1: local maxima of the distance map (approximate medial axis).
    local_max = solid & (radius >= ndi.maximum_filter(radius, size=3, mode="nearest"))
    n1 = run_pass(local_max, min_gain)
    if verbose:
        print(f"  pass 1 (medial-axis balls): {n1} spheres, "
              f"{np.count_nonzero(uncovered)} solid voxels uncovered ({time.time() - t0:.1f} s)")

    n2 = 0
    if fill_remaining and uncovered.any():
        t1 = time.time()
        n2 = run_pass(uncovered.copy(), 0.0)
        if verbose:
            print(f"  pass 2 (fill):              {n2} spheres, "
                  f"{np.count_nonzero(uncovered)} solid voxels uncovered ({time.time() - t1:.1f} s)")

    order = np.argsort(-np.asarray(radii), kind="stable")
    return FitResult(np.asarray(centers, dtype=int).reshape(-1, 3)[order],
                     np.asarray(radii, dtype=float)[order], n1, n2)


def segment_particles(solid: np.ndarray, min_radius: float = 1.0) -> np.ndarray:
    """Split a solid mask into one region per particle (seeds + power-distance partition).

    Steps a-c of the ``packing`` method in the module docstring.

    Parameters
    ----------
    solid : ndarray of bool, shape (nx, ny, nz)
    min_radius : float
        Seeds whose distance-to-pore is smaller than this (in voxels) are
        ignored; solid without a seed stays unassigned.

    Returns
    -------
    ndarray of int32
        Region label per voxel: 1..N for particles, 0 for pore and unassigned solid.
    """
    from scipy.spatial import cKDTree

    # pad with pore so the box faces act as particle surfaces
    dist = ndi.distance_transform_edt(np.pad(solid, 1, constant_values=False))[1:-1, 1:-1, 1:-1]
    cube = np.ones((3, 3, 3), dtype=bool)
    peaks = solid & (dist >= ndi.maximum_filter(dist, footprint=cube, mode="constant")) \
        & (dist >= min_radius)
    peak_lab, n_peaks = ndi.label(peaks, structure=cube)
    if n_peaks == 0:
        return np.zeros(solid.shape, dtype=np.int32)

    ids = np.arange(1, n_peaks + 1)
    pval = np.asarray(ndi.maximum(dist, peak_lab, ids))
    pcen = np.asarray(ndi.center_of_mass(peaks, peak_lab, ids))

    # merge a seed lying inside the inscribed ball of a stronger seed
    tree = cKDTree(pcen)
    owner = np.zeros(n_peaks + 1, dtype=np.int32)
    kept = np.zeros(n_peaks, dtype=bool)
    n_kept = 0
    for m in np.argsort(-pval, kind="stable"):
        near = [k for k in tree.query_ball_point(pcen[m], float(pval[m]) + 1.0)
                if kept[k] and np.linalg.norm(pcen[k] - pcen[m]) < pval[k]]
        if near:
            owner[m + 1] = owner[near[0] + 1]
        else:
            kept[m] = True
            n_kept += 1
            owner[m + 1] = n_kept

    # one centre and inscribed radius per kept seed: those of its strongest peak
    seed_of = np.flatnonzero(kept)
    centres, rad = pcen[seed_of], pval[seed_of]
    comp, _ = ndi.label(solid, structure=cube)
    seed_comp = comp[tuple(np.round(centres).astype(int).T)]

    # power-distance (Laguerre) assignment, in chunks to bound memory
    seed_tree = cKDTree(centres)
    k = min(16, len(centres))
    pts = np.argwhere(solid)
    pts_comp = comp[solid]
    labels = np.zeros(len(pts), dtype=np.int32)
    for i0 in range(0, len(pts), 1_000_000):
        p, pc = pts[i0:i0 + 1_000_000], pts_comp[i0:i0 + 1_000_000]
        d, j = seed_tree.query(p, k=k)
        if k == 1:
            d, j = d[:, None], j[:, None]
        power = d ** 2 - rad[j] ** 2
        power[seed_comp[j] != pc[:, None]] = np.inf
        best = np.argmin(power, axis=1)
        ok = np.isfinite(power[np.arange(len(p)), best])
        labels[i0:i0 + len(p)] = np.where(ok, j[np.arange(len(p)), best] + 1, 0)

    regions = np.zeros(solid.shape, dtype=np.int32)
    regions[solid] = labels
    return regions


_FACE_STEPS = [(a, s) for a in range(3) for s in (1, -1)]


def _fit_region(region: np.ndarray, pore: np.ndarray, offset: np.ndarray):
    """Fit one sphere to a particle region (steps d-e of the ``packing`` method).

    Parameters
    ----------
    region, pore : ndarray of bool
        The particle and the pore mask, cut out of the grid with a one-voxel border.
    offset : ndarray of int, shape (3,)
        Grid index of element (0, 0, 0) of the cut-out.

    Returns
    -------
    (centre, radius)
        Centre in grid index coordinates and radius in voxels.
    """
    mids, surf, nbr = [], [], []
    for axis, step in _FACE_STEPS:
        a = [slice(None)] * 3
        b = [slice(None)] * 3
        if step > 0:
            a[axis], b[axis] = slice(0, -1), slice(1, None)
        else:
            a[axis], b[axis] = slice(1, None), slice(0, -1)
        hit = region[tuple(a)] & pore[tuple(b)]
        idx = np.argwhere(hit).astype(float)
        if step < 0:
            idx[:, axis] += 1  # back to region coordinates
        e = np.zeros(3)
        e[axis] = step
        surf.append(idx)
        nbr.append(idx + e)
        mids.append(idx + 0.5 * e)
    mids, surf, nbr = (np.vstack(v) + offset for v in (mids, surf, nbr))

    vox = np.argwhere(region) + offset
    if len(mids) < 10:  # no usable pore-facing surface: equal-volume sphere at the centroid
        return vox.mean(axis=0), (3.0 * len(vox) / (4.0 * np.pi)) ** (1.0 / 3.0)

    # algebraic sphere fit |p|^2 = 2 c.p + (r^2 - |c|^2)
    A = np.column_stack([2.0 * mids, np.ones(len(mids))])
    sol, *_ = np.linalg.lstsq(A, (mids ** 2).sum(axis=1), rcond=None)
    c = sol[:3]
    r_fit = math.sqrt(max(sol[3] + c @ c, 0.0))

    # radius: between the farthest pore-facing solid voxel and the nearest pore voxel
    hi = np.linalg.norm(nbr - c, axis=1).min()
    d_in = np.linalg.norm(np.unique(surf, axis=0) - c, axis=1)
    d_in = d_in[d_in < hi]
    r = 0.5 * (d_in.max() + hi) if d_in.size else min(r_fit, hi - 1e-3)
    return c, r


def fit_packing(solid: np.ndarray, *, min_radius: float = 1.0,
                verbose: bool = True) -> tuple[FitResult, np.ndarray]:
    """Fit one sphere per particle of a voxelized sphere packing.

    See the ``packing`` method in the module docstring. Lengths in voxels.

    Parameters
    ----------
    solid : ndarray of bool, shape (nx, ny, nz)
    min_radius : float
        Minimum inscribed radius of a particle seed.
    verbose : bool
        Print progress.

    Returns
    -------
    (FitResult, regions)
        The spheres, and the particle label of every voxel (0 = none).
    """
    t0 = time.time()
    regions = segment_particles(solid, min_radius)
    pore_p = np.pad(~solid, 1, constant_values=False)  # outside the grid: no information
    reg_p = np.pad(regions, 1)
    centers, radii = [], []
    for k, sl in enumerate(ndi.find_objects(reg_p), start=1):
        if sl is None:
            continue
        sl = tuple(slice(max(q.start - 1, 0), q.stop + 1) for q in sl)
        offset = np.array([q.start for q in sl]) - 1  # padded -> grid index
        c, r = _fit_region(reg_p[sl] == k, pore_p[sl], offset)
        centers.append(c)
        radii.append(r)
    unassigned = int(np.count_nonzero(solid & (regions == 0)))
    if verbose:
        print(f"  segmentation: {len(radii)} particles, {unassigned} solid voxels without a "
              f"particle ({time.time() - t0:.1f} s)")
    order = np.argsort(-np.asarray(radii), kind="stable")
    fit = FitResult(np.asarray(centers, dtype=float).reshape(-1, 3)[order],
                    np.asarray(radii, dtype=float)[order], len(radii), 0)
    return fit, regions


def voxelize_fit(fit: FitResult, shape: tuple[int, int, int]) -> np.ndarray:
    """Voxelize fitted spheres on their own grid (centre-in-sphere test).

    A voxel is solid when its centre p satisfies ``|p - c|^2 <= r^2`` for at
    least one sphere, as in 2_yade2palabos.py. Centres may be fractional.

    Parameters
    ----------
    fit : FitResult
    shape : (nx, ny, nz)

    Returns
    -------
    ndarray of bool
    """
    solid = np.zeros(shape, dtype=bool)
    for c, r in zip(fit.centers, fit.radii):
        lo = np.maximum(np.ceil(c - r).astype(int), 0)
        hi = np.minimum(np.floor(c + r).astype(int) + 1, shape)
        if np.any(hi <= lo):
            continue
        ax = [np.arange(l, h) - cc for l, h, cc in zip(lo, hi, c)]
        d2 = ax[0][:, None, None] ** 2 + ax[1][None, :, None] ** 2 + ax[2][None, None, :] ** 2
        solid[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] |= d2 <= r * r
    return solid


# --------------------------------------------------------------------------- #
# Labels 0 / 1 / 2 (same convention as 2_yade2palabos.py)
# --------------------------------------------------------------------------- #

def classify_solid(solid: np.ndarray, connectivity: int = 26, periodic: str = "yz",
                   outside: str = "solid") -> np.ndarray:
    """Label a solid mask as 0 = pore, 1 = solid touching pore, 2 = interior solid.

    The neighbourhood test uses array shifts of a padded pore mask.

    Parameters
    ----------
    solid : ndarray of bool, shape (nx, ny, nz)
    connectivity : {6, 18, 26}
        Face, face + edge, or face + edge + corner neighbours.
    periodic : str
        Axes ('x', 'y', 'z') that wrap around.
    outside : {'solid', 'pore'}
        What lies beyond the non-periodic faces.

    Returns
    -------
    ndarray of uint8
    """
    if connectivity not in (6, 18, 26):
        raise ValueError("connectivity must be 6, 18 or 26")
    pore = ~solid
    padded = pore
    for axis, name in enumerate("xyz"):
        width = [(0, 0)] * 3
        width[axis] = (1, 1)
        if name in periodic:
            padded = np.pad(padded, width, mode="wrap")
        else:
            padded = np.pad(padded, width, mode="constant", constant_values=(outside == "pore"))

    nx, ny, nz = solid.shape
    touches = np.zeros(solid.shape, dtype=bool)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                order = abs(dx) + abs(dy) + abs(dz)
                if order == 0 or (connectivity == 6 and order > 1) or (connectivity == 18 and order > 2):
                    continue
                touches |= padded[1 + dx:1 + dx + nx, 1 + dy:1 + dy + ny, 1 + dz:1 + dz + nz]

    labels = np.zeros(solid.shape, dtype=np.uint8)
    labels[solid] = INTERIOR
    labels[solid & touches] = WALL
    return labels


# --------------------------------------------------------------------------- #
# Output
# --------------------------------------------------------------------------- #

def physical_spheres(fit: FitResult, voxel_size: float,
                     origin: tuple[float, float, float]) -> np.ndarray:
    """Convert a FitResult to an (N, 4) array of x, y, z, radius in physical units.

    Voxel (i, j, k) has its centre at ``origin + (i + 0.5, j + 0.5, k + 0.5) * voxel_size``.
    """
    xyz = np.asarray(origin, dtype=float) + (fit.centers + 0.5) * voxel_size
    return np.column_stack([xyz, fit.radii * voxel_size])


def write_particles_csv(spheres: np.ndarray, path: str) -> None:
    """Write spheres as CSV with header ``x,y,z,radius`` (layout of 1_gen_particle.py)."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    np.savetxt(path, spheres, delimiter=",", header="x,y,z,radius", comments="", fmt="%.10g")


def write_palabos_dat(labels: np.ndarray, path: str, slice_order: str = "C") -> None:
    """Write labels as a one-value-per-line .dat file (x slowest; see read_palabos_dat)."""
    data = labels if slice_order == "C" else labels.transpose(0, 2, 1)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    np.savetxt(path, data.reshape(-1), fmt="%d")


def compare(original: np.ndarray, rebuilt: np.ndarray) -> dict:
    """Compare original and reconstructed label arrays.

    Returns
    -------
    dict with porosities, solid-phase IoU, false-pore / false-solid voxel
    counts and the fraction of voxels whose label 0/1/2 agrees.
    """
    s0, s1 = original > 0, rebuilt > 0
    inter = np.count_nonzero(s0 & s1)
    union = np.count_nonzero(s0 | s1)
    return {
        "porosity_original": float(np.mean(~s0)),
        "porosity_rebuilt": float(np.mean(~s1)),
        "solid_iou": inter / union if union else 1.0,
        "false_pore": int(np.count_nonzero(s0 & ~s1)),
        "false_solid": int(np.count_nonzero(~s0 & s1)),
        "label_agreement": float(np.mean(original == rebuilt)),
    }


# --------------------------------------------------------------------------- #
# Visualization
# --------------------------------------------------------------------------- #

def _unit_sphere(n_theta: int = 6, n_phi: int = 10):
    """Return (vertices, triangles) of a low-poly UV unit sphere."""
    theta = np.linspace(0, np.pi, n_theta + 1)[1:-1]
    phi = np.linspace(0, 2 * np.pi, n_phi, endpoint=False)
    t, p = np.meshgrid(theta, phi, indexing="ij")
    ring = np.column_stack([np.sin(t).ravel() * np.cos(p).ravel(),
                            np.sin(t).ravel() * np.sin(p).ravel(),
                            np.cos(t).ravel()])
    verts = np.vstack([[0, 0, 1], ring, [0, 0, -1]])
    n_rings, top, bottom = n_theta - 1, 0, len(verts) - 1
    v = lambda r, k: 1 + r * n_phi + (k % n_phi)  # noqa: E731
    tris = []
    for k in range(n_phi):
        tris.append((top, v(0, k), v(0, k + 1)))
        tris.append((bottom, v(n_rings - 1, k + 1), v(n_rings - 1, k)))
        for r in range(n_rings - 1):
            tris.append((v(r, k), v(r + 1, k), v(r + 1, k + 1)))
            tris.append((v(r, k), v(r + 1, k + 1), v(r, k + 1)))
    return verts, np.asarray(tris)


def _is_wsl() -> bool:
    """Return True when running under Windows Subsystem for Linux."""
    if os.environ.get("WSL_DISTRO_NAME"):
        return True
    try:
        with open("/proc/version", encoding="ascii", errors="ignore") as fh:
            return "microsoft" in fh.read().lower()
    except OSError:
        return False


def open_in_browser(path: str) -> bool:
    """Open an HTML file in a web browser; return True if a viewer was launched.

    Under WSL there is usually no Linux browser (``xdg-open`` fails), so the
    file is handed to Windows: ``wslview`` (package ``wslu``) if installed,
    otherwise ``explorer.exe`` with the Windows form of the path
    (``\\\\wsl.localhost\\<distro>\\...``), which opens the default Windows
    browser. Elsewhere Python's ``webbrowser`` module is used. If nothing
    works, the path to paste into a browser is printed.
    """
    path = os.path.abspath(path)
    if _is_wsl():
        try:
            win_path = subprocess.run(["wslpath", "-w", path], capture_output=True,
                                      text=True, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            win_path = None
        for cmd in (["wslview", path], ["explorer.exe", win_path]):
            if cmd[1] and shutil.which(cmd[0]):
                try:
                    # explorer.exe returns exit code 1 even on success: do not check it
                    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                   timeout=30)
                    print(f"Opened in the Windows browser: {win_path or path}")
                    return True
                except (OSError, subprocess.SubprocessError):
                    continue
        print("Could not open a browser. Paste this into a Windows browser:")
        print(f"  {win_path or path}")
        return False
    try:
        if webbrowser.open("file://" + path):
            return True
    except webbrowser.Error:
        pass
    print(f"Could not open a browser. Open this file manually: file://{path}")
    return False


def plot_plotly(labels: np.ndarray, spheres: np.ndarray, voxel_size: float,
                origin, html_path: str, show: bool = False,
                max_spheres: int = 3000, max_points: int = 200_000) -> str:
    """Write an interactive plotly 3-D figure as a self-contained HTML file.

    Traces (toggle them by clicking the legend):
    * fitted spheres: one triangle mesh, coloured by radius;
    * wall voxels (label 1) of the original .dat, hidden at start;
    * outline of the grid box.

    Parameters
    ----------
    labels : ndarray of uint8, shape (nx, ny, nz)
        Original labels.
    spheres : ndarray, shape (N, 4)
        x, y, z, radius in physical units.
    voxel_size : float
    origin : sequence of 3 floats
    html_path : str
        Output HTML file.
    show : bool
        Open the file in the default web browser.
    max_spheres : int
        Only the largest ``max_spheres`` spheres are meshed (the browser slows
        down beyond a few thousand).
    max_points : int
        Wall voxels are subsampled to at most this many markers.

    Returns
    -------
    str
        Path of the HTML file.
    """
    import plotly.graph_objects as go

    fig = go.Figure()
    sph = spheres[:max_spheres]
    if len(sph):
        uv, ut = _unit_sphere()
        nv = len(uv)
        # float32 / int32 keep the HTML file small (plotly stores arrays as binary)
        verts = (uv[None, :, :] * sph[:, None, 3:4] + sph[:, None, :3]).reshape(-1, 3).astype(np.float32)
        tris = (ut[None, :, :] + (np.arange(len(sph)) * nv)[:, None, None]).reshape(-1, 3).astype(np.int32)
        fig.add_trace(go.Mesh3d(
            x=verts[:, 0], y=verts[:, 1], z=verts[:, 2],
            i=tris[:, 0], j=tris[:, 1], k=tris[:, 2],
            intensity=np.repeat(sph[:, 3], nv).astype(np.float32), colorscale="Viridis",
            colorbar=dict(title="radius"), flatshading=False,
            name=f"fitted spheres ({len(sph)} of {len(spheres)})", showlegend=True,
            hoverinfo="skip"))

    wall = np.argwhere(labels == WALL)
    if len(wall) > max_points:
        wall = wall[np.random.default_rng(0).choice(len(wall), max_points, replace=False)]
    wxyz = (np.asarray(origin) + (wall + 0.5) * voxel_size).astype(np.float32)
    fig.add_trace(go.Scatter3d(
        x=wxyz[:, 0], y=wxyz[:, 1], z=wxyz[:, 2], mode="markers",
        marker=dict(size=2, color="#888888", opacity=0.5),
        name="wall voxels of .dat (label 1)", visible="legendonly", hoverinfo="skip"))

    lo = np.asarray(origin, dtype=float)
    hi = lo + np.asarray(labels.shape) * voxel_size
    corners = np.array([[lo[0], lo[1], lo[2]], [hi[0], lo[1], lo[2]], [hi[0], hi[1], lo[2]],
                        [lo[0], hi[1], lo[2]], [lo[0], lo[1], lo[2]], [lo[0], lo[1], hi[2]],
                        [hi[0], lo[1], hi[2]], [hi[0], hi[1], hi[2]], [lo[0], hi[1], hi[2]],
                        [lo[0], lo[1], hi[2]], [None] * 3, [hi[0], lo[1], lo[2]],
                        [hi[0], lo[1], hi[2]], [None] * 3, [hi[0], hi[1], lo[2]],
                        [hi[0], hi[1], hi[2]], [None] * 3, [lo[0], hi[1], lo[2]],
                        [lo[0], hi[1], hi[2]]], dtype=object)
    fig.add_trace(go.Scatter3d(x=corners[:, 0], y=corners[:, 1], z=corners[:, 2],
                               mode="lines", line=dict(color="black", width=2),
                               name="grid box", hoverinfo="skip"))

    nx, ny, nz = labels.shape
    fig.update_layout(
        title=f"Spheres fitted to {nx}x{ny}x{nz} segmented geometry",
        scene=dict(aspectmode="data", xaxis_title="x (Palabos)",
                   yaxis_title="y", zaxis_title="z"),
        legend=dict(x=0, y=1), margin=dict(l=0, r=0, t=40, b=0))
    os.makedirs(os.path.dirname(os.path.abspath(html_path)), exist_ok=True)
    fig.write_html(html_path, include_plotlyjs=True)
    if show:
        open_in_browser(html_path)
    return html_path


def _add_3d_axes(fig):
    """Add a 3-D subplot at position (1, 2, 1), or return None if mplot3d is unusable.

    On Ubuntu, the apt package python3-matplotlib installs an ``mpl_toolkits``
    regular package that shadows the ``mpl_toolkits`` namespace of a newer
    pip-installed matplotlib, so ``projection='3d'`` fails. The pip copy, next
    to the imported matplotlib, is put first on ``mpl_toolkits.__path__``.
    """
    import matplotlib
    try:
        import mpl_toolkits
        sibling = os.path.join(os.path.dirname(os.path.dirname(matplotlib.__file__)), "mpl_toolkits")
        if os.path.isdir(sibling) and sibling not in list(mpl_toolkits.__path__):
            if isinstance(mpl_toolkits.__path__, list):
                mpl_toolkits.__path__.insert(0, sibling)
            else:
                mpl_toolkits.__path__.append(sibling)
        # drop modules cached from the failed import, then register the projection
        for name in [m for m in sys.modules if m.startswith("mpl_toolkits.mplot3d")]:
            del sys.modules[name]
        from mpl_toolkits.mplot3d import Axes3D
        from matplotlib.projections import register_projection
        register_projection(Axes3D)
        return fig.add_subplot(1, 2, 1, projection="3d")
    except Exception:  # broken or missing mplot3d
        return None


def plot_matplotlib(labels: np.ndarray, rebuilt: np.ndarray, spheres: np.ndarray,
                    voxel_size: float, origin, png_path: str | None = None,
                    show: bool = True, max_spheres: int = 3000) -> None:
    """Interactive matplotlib figure: 3-D sphere view and slice comparison.

    Left: sphere centres in 3-D, marker area proportional to radius^2 (rotate
    with the mouse). Right: one x-slice comparing the original solid with the
    voxelized spheres. Grey: solid in both; red: solid only in the original
    (missed); blue: solid only in the reconstruction. A slider selects the
    x-slice.

    Parameters
    ----------
    labels, rebuilt : ndarray of uint8, shape (nx, ny, nz)
        Original and reconstructed labels.
    spheres : ndarray, shape (N, 4)
    voxel_size : float
    origin : sequence of 3 floats
    png_path : str, optional
        Save a snapshot (middle slice) to this file.
    show : bool
        Open the interactive window (needs a GUI backend).
    max_spheres : int
        Plot only the largest ``max_spheres`` spheres in 3-D.
    """
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.widgets import Slider

    s0, s1 = labels > 0, rebuilt > 0
    diff = np.zeros(labels.shape, dtype=np.uint8)
    diff[s0 & s1] = 1
    diff[s0 & ~s1] = 2
    diff[~s0 & s1] = 3
    cmap = ListedColormap(["white", "#9e9e9e", "#d62728", "#1f77b4"])

    fig = plt.figure(figsize=(13, 6))
    sph = spheres[:max_spheres]
    ax3 = _add_3d_axes(fig)
    if ax3 is None:
        print("matplotlib 3-D axes unavailable (see _add_3d_axes); showing slices only")
        ax3 = fig.add_subplot(1, 2, 1)
        ax3.axis("off")
        ax3.text(0.5, 0.5, "3-D view unavailable:\nuse --backend plotly", ha="center", va="center")
    else:
        sc = ax3.scatter(sph[:, 0], sph[:, 1], sph[:, 2], c=sph[:, 3], cmap="viridis",
                         s=(sph[:, 3] / voxel_size) ** 2 * 4, alpha=0.6, edgecolors="none")
        fig.colorbar(sc, ax=ax3, shrink=0.6, label="radius")
        ax3.set_xlabel("x (Palabos)")
        ax3.set_ylabel("y")
        ax3.set_zlabel("z")
        ax3.set_title(f"sphere centres ({len(sph)} of {len(spheres)})")
        try:
            ax3.set_box_aspect(labels.shape)
        except AttributeError:  # matplotlib < 3.3
            pass

    ax2 = fig.add_subplot(1, 2, 2)
    nx, ny, nz = labels.shape
    x0 = nx // 2
    extent = [origin[2], origin[2] + nz * voxel_size, origin[1], origin[1] + ny * voxel_size]
    im = ax2.imshow(diff[x0], cmap=cmap, vmin=0, vmax=3, origin="lower",
                    extent=extent, interpolation="nearest")
    ax2.set_xlabel("z")
    ax2.set_ylabel("y")
    title = "x-slice {}: grey both, red missed, blue extra"
    ax2.set_title(title.format(x0))

    fig.subplots_adjust(bottom=0.15)
    slider = Slider(fig.add_axes([0.58, 0.04, 0.3, 0.03]), "x-slice", 0, nx - 1,
                    valinit=x0, valstep=1)

    def update(val):
        k = int(val)
        im.set_data(diff[k])
        ax2.set_title(title.format(k))
        fig.canvas.draw_idle()

    slider.on_changed(update)
    fig._slider = slider  # keep a reference so the widget stays alive
    if png_path:
        os.makedirs(os.path.dirname(os.path.abspath(png_path)), exist_ok=True)
        fig.savefig(png_path, dpi=120)
    if show:
        plt.show()
    else:
        plt.close(fig)


# --------------------------------------------------------------------------- #
# Command line
# --------------------------------------------------------------------------- #

def build_parser() -> argparse.ArgumentParser:
    """Return the argparse parser of the command-line interface."""
    p = argparse.ArgumentParser(
        description="Fit spheres (x, y, z, radius) to a segmented Palabos .dat geometry "
                    "and visualize them.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("dat", help="segmented .dat file (0 pore, 1 wall solid, 2 interior solid)")
    p.add_argument("-o", "--output", help="output CSV (default: <dat stem>_spheres.csv next to the .dat)")
    p.add_argument("--shape", type=int, nargs=3, metavar=("NX", "NY", "NZ"),
                   help="grid size (default: from the file name or a cube root)")
    p.add_argument("--slice-order", choices=("C", "F"), default="C",
                   help="order inside each x-slice: C z fastest (Palabos, 2_yade2palabos.py), "
                        "F y fastest (porousmedia write_palabos_dat)")
    p.add_argument("--voxel-size", type=float,
                   help="voxel edge length in CSV length units "
                        "(default: from <dat>.info, else 1)")
    p.add_argument("--origin", type=float, nargs=3, metavar=("X0", "Y0", "Z0"),
                   help="lower corner of voxel (0,0,0) (default: from <dat>.info, else 0 0 0)")

    g = p.add_argument_group("sphere fitting (lengths in voxels)")
    g.add_argument("--method", choices=("packing", "cover"), default="packing",
                   help="packing: one sphere per particle (sphere packings); "
                        "cover: many spheres reproducing any solid shape")
    g.add_argument("--min-radius", type=float,
                   help="packing: minimum particle seed radius (default 1); "
                        "cover: discard spheres smaller than this (default 0)")
    g.add_argument("--min-gain", type=float, default=0.2,
                   help="cover, pass 1: fraction of a ball that must be newly covered")
    g.add_argument("--radius-offset", type=float, default=-1e-3,
                   help="cover: radius = distance-to-pore + offset (< 0); "
                        "about -0.5 for smoother spheres")
    g.add_argument("--clip-to-box", action="store_true",
                   help="cover: keep every sphere inside the grid box")
    g.add_argument("--no-fill", action="store_true",
                   help="cover: skip pass 2 (fewer spheres, solid not fully covered)")

    c = p.add_argument_group("check (labels of the re-voxelized spheres)")
    c.add_argument("--connectivity", type=int, choices=(6, 18, 26), default=26)
    c.add_argument("--periodic", default="yz", help="periodic axes, e.g. 'yz' or '' for none")
    c.add_argument("--outside", choices=("solid", "pore"), default="solid",
                   help="what lies beyond non-periodic faces")
    c.add_argument("--write-dat", metavar="PATH",
                   help="also write the re-voxelized labels as a .dat file (same --slice-order)")

    v = p.add_argument_group("visualization")
    v.add_argument("--backend", choices=("plotly", "matplotlib", "none"), default="plotly")
    v.add_argument("--html", help="plotly HTML file (default: <output stem>.html)")
    v.add_argument("--png", help="matplotlib: save a snapshot PNG")
    v.add_argument("--show", action="store_true",
                   help="open the figure (browser for plotly, window for matplotlib); "
                        "under WSL the Windows default browser is used")
    v.add_argument("--max-plot-spheres", type=int, default=3000,
                   help="plot only the largest N spheres")
    return p


def main(argv: list[str] | None = None) -> int:
    """Run the command-line interface. Returns the process exit code."""
    args = build_parser().parse_args(argv)
    if not set(args.periodic) <= set("xyz"):
        sys.exit("error: --periodic may contain only x, y, z")
    stem = os.path.splitext(args.dat)[0]
    out_csv = args.output or stem + "_spheres.csv"

    t0 = time.time()
    labels = read_palabos_dat(args.dat, tuple(args.shape) if args.shape else None, args.slice_order)
    nx, ny, nz = labels.shape
    counts = np.bincount(labels.ravel(), minlength=3)
    print(f"Read {args.dat}: grid {nx} x {ny} x {nz} (slice order {args.slice_order})")
    print(f"  labels 0/1/2: {counts[0]} / {counts[1]} / {counts[2]}, porosity {counts[0] / labels.size:.4f}")

    info = read_info(args.dat)
    for key, default in (("voxel_size", 1.0), ("origin", (0.0, 0.0, 0.0))):
        if getattr(args, key) is not None:
            source = "command line"
        elif key in info:
            setattr(args, key, info[key])
            source = info["path"]
        else:
            setattr(args, key, default)
            source = "default (voxel units)"
        print(f"  {key}: {getattr(args, key)}  [{source}]")
    if args.voxel_size <= 0:
        sys.exit("error: voxel size must be positive")
    args.origin = tuple(float(v) for v in args.origin)

    print(f"Fitting spheres (method: {args.method}) ...")
    if args.method == "packing":
        fit, _ = fit_packing(labels > 0, min_radius=1.0 if args.min_radius is None else args.min_radius)
    else:
        fit = fit_spheres(labels > 0, min_gain=args.min_gain,
                          min_radius=0.0 if args.min_radius is None else args.min_radius,
                          radius_offset=args.radius_offset, clip_to_box=args.clip_to_box,
                          fill_remaining=not args.no_fill)
    spheres = physical_spheres(fit, args.voxel_size, args.origin)
    write_particles_csv(spheres, out_csv)

    rebuilt = classify_solid(voxelize_fit(fit, labels.shape), args.connectivity,
                             args.periodic, args.outside)
    stats = compare(labels, rebuilt)
    if args.write_dat:
        write_palabos_dat(rebuilt, args.write_dat, args.slice_order)

    r = fit.radii
    print(f"\nWrote {len(r)} spheres to {out_csv}")
    if len(r):
        print(f"  radius (voxels): min {r.min():.3f}, median {np.median(r):.3f}, max {r.max():.3f}")
        print(f"  radius (CSV units): min {r.min() * args.voxel_size:.4g}, "
              f"max {r.max() * args.voxel_size:.4g}")
    print("Reconstruction check (spheres voxelized again on the same grid):")
    print(f"  porosity original / rebuilt: {stats['porosity_original']:.4f} / {stats['porosity_rebuilt']:.4f}")
    print(f"  solid-phase IoU: {stats['solid_iou']:.4f}  "
          f"(solid missed: {stats['false_pore']}, extra solid: {stats['false_solid']} voxels)")
    print(f"  label 0/1/2 agreement: {stats['label_agreement']:.4f}")
    if args.write_dat:
        print(f"  re-voxelized labels written to {args.write_dat}")

    if args.backend == "plotly":
        try:
            html = plot_plotly(labels, spheres, args.voxel_size, args.origin,
                               args.html or os.path.splitext(out_csv)[0] + ".html",
                               show=args.show, max_spheres=args.max_plot_spheres)
            print(f"Interactive figure: {html}")
        except ImportError:
            print("plotly is not installed (pip install plotly); use --backend matplotlib")
    elif args.backend == "matplotlib":
        plot_matplotlib(labels, rebuilt, spheres, args.voxel_size, args.origin,
                        png_path=args.png, show=args.show, max_spheres=args.max_plot_spheres)
        if args.png:
            print(f"Snapshot: {args.png}")
    print(f"Done in {time.time() - t0:.1f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
