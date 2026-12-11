#!/usr/bin/env python3
"""
yade_to_palabos.py -- Voxelize a YADE sphere packing into a segmented Palabos .dat geometry.

Overview
--------
Reads a YADE particle export (one sphere per row: x, y, z, radius), rasterises the
spheres on a regular Cartesian grid and writes a three-phase segmented geometry
as plain text that a Palabos ``MultiScalarField3D<int>`` can read with
``plb_ifstream >> field``.

Cell labels
-----------
    0  pore space                      (fluid / electrolyte / air)
    1  solid cell with >= 1 pore neighbour (wall cell -> bounce-back in Palabos)
    2  interior solid cell, no pore neighbour (-> NoDynamics in Palabos)

This is the labelling used by the Palabos ``showCases/porousMedia``-style
permeability examples (0 = fluid, 1 = bounce-back, 2 = no dynamics).

Units
-----
All lengths are in micrometres (µm): the CSV coordinates and radii, as well as
``--voxel-size`` and ``--margin``. The voxel size is also reported in metres
(the physical lattice spacing ``dx`` to use in Palabos unit conversion).

Usage
-----
    python3 yade_to_palabos.py particles.csv --voxel-size 0.5
    python3 yade_to_palabos.py particles.csv -o electrode.dat --voxel-size 0.5 \\
        --margin 5 --margin-axes x --margin-fill pore --connectivity 26

Run with ``--help`` for all options. The functions ``read_particles``,
``build_grid``, ``voxelize_spheres``, ``classify_solid`` and
``write_palabos_dat`` can be imported and used from other scripts (e.g. directly
inside a YADE session, passing an (N, 4) array built from ``O.bodies``).

Inputs
------
* A text file with one particle per row. Columns are, by default, x, y, z, r.
  - Delimiter is auto-detected: comma, semicolon, tab, or any whitespace
    (YADE's ``export.text`` writes whitespace-separated columns).
  - Lines starting with ``#`` and blank lines are ignored.
  - A non-comment header line is detected automatically: if the first data line
    contains a field that is not a number, it is treated as a header and skipped.
    Files with no header are handled the same way (the first line is numeric, so
    it is read as data).
  - Each data row must contain exactly 4 numeric, finite fields with radius > 0.
    Use ``--usecols`` if your file has extra columns (e.g. ``--usecols 0,1,2,3``
    with ids or other columns after them).
* A voxel size ``h`` in µm (same unit as the CSV).

Geometry and grid
-----------------
* The packing bounding box is [min(c - r), max(c + r)] per axis, so it encloses
  every sphere in full.
* The number of voxels along each axis is ceil(extent / h). The margin is
  rounded up to a whole number of voxels on each padded side. Voxel (i, j, k)
  has its centre at ``origin + (i + 0.5, j + 0.5, k + 0.5) * h``.
* Solid test: a voxel is solid if its centre satisfies
  ``|x_centre - c|^2 <= r^2`` for at least one sphere (closed ball, inclusive).
  Overlapping spheres are simply unioned.
* Margin voxels (outside the packing bounding box) are filled with pore or
  solid according to ``--margin-fill``. Spheres are never rasterised into the
  margin because the bounding box already contains every sphere.

Neighbourhood used for labels 1 vs 2
------------------------------------
``--connectivity`` selects which neighbours count when deciding whether a solid
cell touches pore space:
    6  face neighbours only
    18 face + edge neighbours
    26 face + edge + corner neighbours (default). A solid cell touching pore
       space only through a corner becomes a wall cell (1). This matches the
       D3Q19/D3Q27 lattices, where populations stream along edge and corner
       diagonals; with D3Q19, 18 is the tightest safe choice.
Neighbours outside the grid are treated as solid (``--outside solid``, default)
or pore (``--outside pore``), except along axes listed in ``--periodic``
(default ``yz``), where the opposite face of the grid is used.

The defaults (26-connectivity, periodic in y and z, solid beyond the x faces)
reproduce the labelling of the reference file ``porous_demo_64_64_64.dat``:
recomputing labels 1/2 from its pore mask with these settings matches it in all
but 6 of 262,144 cells.

Output file layout (Palabos .dat, one-dimensional serialization)
----------------------------------------------------------------
The file is a flat sequence of nx * ny * nz integers, ONE VALUE PER LINE
('\\n' after every value, including the last), with no header, no blank lines
and no other separators. This is the compact serialization that Palabos reads
into a ``MultiScalarField3D<int>`` with ``plb_ifstream >> field``.

The order is Palabos's native memory order: x is the slowest index, then y, and
z is the fastest. Value number ``n`` (0-based, i.e. line ``n + 1``) is
``labels[x, y, z]`` with

    n = z + nz * (y + ny * x)

so the first ny * nz lines are the x = 0 slice, the next ny * nz lines are the
x = 1 slice, and so on. Within a slice, z runs fastest. The grid dimensions are
not stored in the file: Palabos must be told nx, ny, nz separately. By default
the output name carries them, as in the reference ``porous_demo_64_64_64.dat``
(``<input stem>_<nx>_<ny>_<nz>.dat``).

Because the .dat file must contain only numbers, the metadata header (source
file, voxel size, dimensions, date, ...) goes to a sidecar text file
``<output>.info`` (``--header sidecar``, default), or is skipped with
``--header none``.

Assumptions
-----------
* Coordinates and radii are in µm; ``--voxel-size`` and ``--margin`` too.
* x in the CSV is Palabos's x (slowest index, normally the filling/flow
  direction). If the electrolyte should enter along another YADE axis, permute
  the coordinate columns with ``--usecols`` (e.g. ``--usecols 2,1,0,3`` makes
  YADE z the Palabos x).
* Runs with only the Python standard library and NumPy (as shipped with
  YADE 2022.01a / Python 3.10). No SciPy is required.
* Memory: the grid is held as one bool array plus one uint8 array
  (about 2-3 bytes per voxel at peak during classification).
"""

from __future__ import annotations

import argparse
import datetime
import math
import os
import sys
import time
from dataclasses import dataclass

import numpy as np

PORE = 0
WALL = 1        # solid with at least one pore neighbour
INTERIOR = 2    # solid with no pore neighbour

UM_TO_M = 1.0e-6                # input length unit (µm) to metres

_DELIMITERS = (",", ";", "\t")  # checked in this order; fallback is whitespace


class ParticleFileError(ValueError):
    """Raised when the particle file cannot be parsed or contains invalid rows."""


# --------------------------------------------------------------------------- #
# CSV parsing
# --------------------------------------------------------------------------- #

def detect_delimiter(lines: list[str]) -> str | None:
    """Guess the column delimiter from sample data lines.

    Parameters
    ----------
    lines : list of str
        A few non-comment, non-blank lines from the file.

    Returns
    -------
    str or None
        ``','``, ``';'`` or ``'\\t'`` if that character appears in every sample
        line, otherwise ``None``, meaning "split on any run of whitespace".
    """
    for d in _DELIMITERS:
        if lines and all(d in ln for ln in lines):
            return d
    return None


def _split_fields(line: str, delimiter: str | None) -> list[str]:
    """Split one line into stripped fields, dropping one trailing empty field.

    Parameters
    ----------
    line : str
        Raw line without the newline.
    delimiter : str or None
        Delimiter from :func:`detect_delimiter`; ``None`` splits on whitespace.

    Returns
    -------
    list of str
        The fields. A trailing delimiter (``"1,2,3,4,"``) does not create an
        extra empty field.
    """
    if delimiter is None:
        return line.split()
    fields = [f.strip() for f in line.split(delimiter)]
    if fields and fields[-1] == "":
        fields.pop()
    return fields


def _is_float(s: str) -> bool:
    """Return True if ``s`` parses as a float."""
    try:
        float(s)
        return True
    except ValueError:
        return False


def read_particles(path: str,
                   usecols: tuple[int, int, int, int] | None = None,
                   skip_bad_rows: bool = False,
                   max_reported: int = 20) -> tuple[np.ndarray, dict]:
    """Read and validate a YADE particle file.

    Parameters
    ----------
    path : str
        Path to the CSV/text file.
    usecols : tuple of 4 ints, optional
        Zero-based column indices of x, y, z, r. If ``None`` (default), every
        data row must have exactly four fields, read as x, y, z, r. If given,
        a row only needs enough fields to contain these columns.
    skip_bad_rows : bool
        If False (default), any malformed row aborts with a
        :class:`ParticleFileError` that lists the offending lines. If True,
        malformed rows are reported on stderr and skipped.
    max_reported : int
        Maximum number of malformed rows quoted in the report.

    Returns
    -------
    particles : ndarray, shape (N, 4), float64
        Columns x, y, z, r.
    info : dict
        ``delimiter``, ``header`` (header line or None), ``n_bad`` (rows
        skipped), ``n_rows`` (valid rows).

    Raises
    ------
    ParticleFileError
        On malformed rows (unless ``skip_bad_rows``) or if no valid row exists.
    """
    with open(path, "r", encoding="utf-8-sig") as fh:  # utf-8-sig strips a BOM
        raw = fh.read().splitlines()

    # (line_number, text) for lines that are neither blank nor '#' comments
    data = [(i + 1, ln.strip()) for i, ln in enumerate(raw)
            if ln.strip() and not ln.lstrip().startswith("#")]
    if not data:
        raise ParticleFileError(f"{path}: no data lines found")

    delimiter = detect_delimiter([t for _, t in data[:20]])
    cols = usecols if usecols is not None else (0, 1, 2, 3)
    need = max(cols) + 1

    # Header detection: the first data line is a header if any of the used
    # fields is not numeric. A numeric first line is kept as data.
    header = None
    first_fields = _split_fields(data[0][1], delimiter)
    if len(first_fields) < need or not all(_is_float(first_fields[c]) for c in cols):
        if any(not _is_float(f) for f in first_fields):
            header = data[0][1]
            data = data[1:]

    values = np.empty((len(data), 4), dtype=np.float64)
    bad: list[tuple[int, str, str]] = []
    n = 0
    for lineno, text in data:
        fields = _split_fields(text, delimiter)
        if usecols is None and len(fields) != 4:
            bad.append((lineno, text, f"expected 4 fields, found {len(fields)}"))
            continue
        if len(fields) < need:
            bad.append((lineno, text, f"expected at least {need} fields, found {len(fields)}"))
            continue
        try:
            row = [float(fields[c]) for c in cols]
        except ValueError:
            bad.append((lineno, text, "non-numeric value"))
            continue
        if not all(math.isfinite(v) for v in row):
            bad.append((lineno, text, "NaN or infinite value"))
            continue
        if row[3] <= 0.0:
            bad.append((lineno, text, f"radius must be > 0 (got {row[3]:g})"))
            continue
        values[n] = row
        n += 1

    if bad:
        report = "\n".join(f"  line {ln}: {why}: {txt[:80]!r}" for ln, txt, why in bad[:max_reported])
        more = f"\n  ... and {len(bad) - max_reported} more" if len(bad) > max_reported else ""
        msg = f"{path}: {len(bad)} malformed row(s):\n{report}{more}"
        if not skip_bad_rows:
            raise ParticleFileError(msg + "\n(use --skip-bad-rows to ignore them)")
        print("WARNING: " + msg + "\nThese rows were skipped.", file=sys.stderr)

    if n == 0:
        raise ParticleFileError(f"{path}: no valid particle rows")

    info = {"delimiter": delimiter, "header": header, "n_bad": len(bad), "n_rows": n}
    return values[:n], info


# --------------------------------------------------------------------------- #
# Grid
# --------------------------------------------------------------------------- #

@dataclass
class Grid:
    """Regular voxel grid.

    Attributes
    ----------
    origin : ndarray (3,)
        Coordinates of the lower corner of voxel (0, 0, 0).
    voxel_size : float
        Edge length ``h`` of a cubic voxel.
    shape : tuple of int
        (nx, ny, nz).
    core_lo, core_hi : tuple of int
        Index range [core_lo, core_hi) per axis covering the packing bounding
        box, i.e. everything that is not margin.
    bbox_min, bbox_max : ndarray (3,)
        Packing bounding box (sphere surfaces included).
    """
    origin: np.ndarray
    voxel_size: float
    shape: tuple
    core_lo: tuple
    core_hi: tuple
    bbox_min: np.ndarray
    bbox_max: np.ndarray

    @property
    def n_voxels(self) -> int:
        """Total number of voxels."""
        return int(np.prod(self.shape, dtype=np.int64))

    def core_slices(self) -> tuple:
        """Return a tuple of slices selecting the non-margin region."""
        return tuple(slice(lo, hi) for lo, hi in zip(self.core_lo, self.core_hi))


def build_grid(particles: np.ndarray, voxel_size: float,
               margin: float = 0.0, margin_axes: str = "xyz") -> Grid:
    """Build a voxel grid covering the packing bounding box plus a margin.

    Parameters
    ----------
    particles : ndarray (N, 4)
        x, y, z, r.
    voxel_size : float
        Voxel edge length, same unit as the coordinates. Must be > 0.
    margin : float
        Padding thickness added on both sides of each axis in ``margin_axes``.
        Rounded up to a whole number of voxels.
    margin_axes : str
        Any combination of ``'x'``, ``'y'``, ``'z'``. Only these axes are padded,
        e.g. ``'x'`` to add an electrolyte reservoir at the inlet and outlet.

    Returns
    -------
    Grid
    """
    if voxel_size <= 0:
        raise ValueError("voxel_size must be > 0")
    if margin < 0:
        raise ValueError("margin must be >= 0")
    c, r = particles[:, :3], particles[:, 3:4]
    bbox_min = (c - r).min(axis=0)
    bbox_max = (c + r).max(axis=0)
    extent = bbox_max - bbox_min

    # The small tolerance avoids an extra voxel when extent/h is an integer up to round-off.
    n_core = np.maximum(1, np.ceil(extent / voxel_size - 1e-9)).astype(np.int64)
    n_margin = np.array([int(math.ceil(margin / voxel_size - 1e-9)) if ax in margin_axes.lower() else 0
                         for ax in "xyz"], dtype=np.int64)

    shape = tuple(int(v) for v in n_core + 2 * n_margin)
    origin = bbox_min - n_margin * voxel_size
    return Grid(origin=origin, voxel_size=float(voxel_size), shape=shape,
                core_lo=tuple(int(v) for v in n_margin),
                core_hi=tuple(int(v) for v in n_margin + n_core),
                bbox_min=bbox_min, bbox_max=bbox_max)


# --------------------------------------------------------------------------- #
# Voxelization
# --------------------------------------------------------------------------- #

def voxelize_spheres(particles: np.ndarray, grid: Grid,
                     max_batch_elements: int = 8_000_000) -> np.ndarray:
    """Rasterise spheres: mark voxels whose centre lies inside any sphere.

    Each sphere only touches the voxels in its own bounding cube, so the cost
    is proportional to N * (2r/h)^3, not to the grid size. Spheres are grouped
    by bounding-cube width ``w`` (in voxels) so that a whole batch is handled
    by one vectorised NumPy expression with no per-voxel or per-sphere Python loop.

    Solid test (explicit): voxel (i, j, k) with centre
    ``p = origin + (i + 0.5, j + 0.5, k + 0.5) * h`` is solid if
    ``(p_x - c_x)^2 + (p_y - c_y)^2 + (p_z - c_z)^2 <= r^2`` for some sphere.

    Parameters
    ----------
    particles : ndarray (N, 4)
        x, y, z, r.
    grid : Grid
        Grid from :func:`build_grid`.
    max_batch_elements : int
        Upper bound on ``batch * w^3`` per vectorised step; limits temporary
        memory (about 10 bytes per element).

    Returns
    -------
    solid : ndarray of bool, shape grid.shape
    """
    h = grid.voxel_size
    origin = grid.origin
    shape = np.asarray(grid.shape, dtype=np.int64)
    solid = np.zeros(grid.shape, dtype=bool)

    centres = particles[:, :3]
    radii = particles[:, 3]
    r2 = radii * radii

    # First voxel index whose centre is >= c - r:  origin + (i + 0.5) h >= c - r
    lo = np.ceil((centres - radii[:, None] - origin) / h - 0.5).astype(np.int64)
    # The number of voxel centres in [c - r, c + r] is at most floor(2r/h) + 1; one more for round-off.
    width = np.floor(2.0 * radii / h).astype(np.int64) + 2

    for w in np.unique(width):
        members = np.nonzero(width == w)[0]
        offsets = np.arange(w, dtype=np.int64)
        batch = max(1, int(max_batch_elements // (w ** 3)))
        for start in range(0, members.size, batch):
            sel = members[start:start + batch]
            idx = lo[sel][:, :, None] + offsets                       # (b, 3, w) voxel indices per axis
            coord = origin[None, :, None] + (idx + 0.5) * h           # voxel-centre coordinates
            d2 = (coord - centres[sel][:, :, None]) ** 2              # squared distance per axis
            # Indices outside the grid get an infinite distance, so they fail the test.
            d2[(idx < 0) | (idx >= shape[None, :, None])] = np.inf
            inside = (d2[:, 0, :, None, None] + d2[:, 1, None, :, None] + d2[:, 2, None, None, :]
                      <= r2[sel][:, None, None, None])               # (b, w, w, w)
            b, a, bb, cc = np.nonzero(inside)
            solid[idx[b, 0, a], idx[b, 1, bb], idx[b, 2, cc]] = True
    return solid


def apply_margin_fill(solid: np.ndarray, grid: Grid, fill: str = "pore") -> None:
    """Set margin voxels (outside the packing bounding box) to pore or solid in place.

    Parameters
    ----------
    solid : ndarray of bool
        Solid mask, modified in place.
    grid : Grid
        Grid describing the core (non-margin) region.
    fill : {'pore', 'solid'}
        Phase assigned to every margin voxel.
    """
    if fill not in ("pore", "solid"):
        raise ValueError("fill must be 'pore' or 'solid'")
    if grid.core_lo == (0, 0, 0) and grid.core_hi == tuple(grid.shape):
        return
    core = np.zeros(grid.shape, dtype=bool)
    core[grid.core_slices()] = True
    solid[~core] = (fill == "solid")


# --------------------------------------------------------------------------- #
# Classification
# --------------------------------------------------------------------------- #

def neighbour_offsets(connectivity: int) -> list[tuple[int, int, int]]:
    """Return the neighbour offsets for a 3-D connectivity.

    Parameters
    ----------
    connectivity : {6, 18, 26}
        6 = face, 18 = face + edge, 26 = face + edge + corner neighbours.

    Returns
    -------
    list of (dx, dy, dz)
    """
    max_nonzero = {6: 1, 18: 2, 26: 3}
    if connectivity not in max_nonzero:
        raise ValueError("connectivity must be 6, 18 or 26")
    return [(dx, dy, dz)
            for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)
            if 0 < abs(dx) + abs(dy) + abs(dz) <= max_nonzero[connectivity]]


def _pad_one(mask: np.ndarray, outside_value: bool, periodic: str) -> np.ndarray:
    """Pad a 3-D boolean mask by one cell on every side.

    Periodic axes are padded by wrapping; others are padded with ``outside_value``.

    Parameters
    ----------
    mask : ndarray of bool, 3-D
    outside_value : bool
        Value used beyond non-periodic faces.
    periodic : str
        Axes ('x', 'y', 'z') to wrap.

    Returns
    -------
    ndarray of bool, shape mask.shape + 2 on every axis.
    """
    out = mask
    for axis, name in enumerate("xyz"):
        pw = [(0, 0)] * 3
        pw[axis] = (1, 1)
        if name in periodic.lower():
            out = np.pad(out, pw, mode="wrap")
        else:
            out = np.pad(out, pw, mode="constant", constant_values=outside_value)
    return out


def classify_solid(solid: np.ndarray, connectivity: int = 26,
                   outside: str = "solid", periodic: str = "yz") -> np.ndarray:
    """Label voxels as pore (0), wall solid (1) or interior solid (2).

    A solid voxel is a wall (1) if any neighbour in the chosen connectivity is
    pore; otherwise it is interior (2). The neighbour test is built by OR-ing
    shifted views of a one-cell-padded pore mask, one shift per neighbour
    offset (at most 26 whole-array operations).

    Parameters
    ----------
    solid : ndarray of bool, shape (nx, ny, nz)
    connectivity : {6, 18, 26}
        Neighbourhood used for the adjacency test.
    outside : {'solid', 'pore'}
        Phase assumed for neighbours beyond non-periodic grid faces.
    periodic : str
        Axes ('x', 'y', 'z') that wrap around for the adjacency test.
        Default 'yz' matches the reference porous_demo_64_64_64.dat; pass '' for none.

    Returns
    -------
    labels : ndarray of uint8, shape (nx, ny, nz)
    """
    if outside not in ("solid", "pore"):
        raise ValueError("outside must be 'solid' or 'pore'")
    pore = ~solid
    padded = _pad_one(pore, outside_value=(outside == "pore"), periodic=periodic)
    nx, ny, nz = solid.shape
    touches_pore = np.zeros_like(pore)
    for dx, dy, dz in neighbour_offsets(connectivity):
        np.logical_or(touches_pore,
                      padded[1 + dx:1 + dx + nx, 1 + dy:1 + dy + ny, 1 + dz:1 + dz + nz],
                      out=touches_pore)
    del padded

    labels = np.full(solid.shape, INTERIOR, dtype=np.uint8)
    labels[pore] = PORE
    labels[solid & touches_pore] = WALL
    return labels


# --------------------------------------------------------------------------- #
# Output
# --------------------------------------------------------------------------- #

def make_header(source: str, grid: Grid, connectivity: int, margin_fill: str,
                n_particles: int, outside: str, periodic: str) -> list[str]:
    """Build the metadata lines written as the header (without the '#' prefix).

    Parameters
    ----------
    source : str
        Input particle file path.
    grid : Grid
    connectivity : int
    margin_fill : str
    n_particles : int
    outside : str
    periodic : str

    Returns
    -------
    list of str
    """
    nx, ny, nz = grid.shape
    o = grid.origin
    h = grid.voxel_size
    return [
        "Palabos segmented geometry generated by yade_to_palabos.py",
        f"source_file: {os.path.abspath(source)}",
        f"generated: {datetime.datetime.now().isoformat(timespec='seconds')}",
        f"n_particles: {n_particles}",
        "length_unit: um",
        f"voxel_size: {h:.9g} um  (dx = {h * UM_TO_M:.9g} m)",
        f"grid_dims (nx ny nz): {nx} {ny} {nz}",
        f"domain_size (um): {nx * h:.9g} {ny * h:.9g} {nz * h:.9g}",
        f"origin (lower corner of voxel 0,0,0, um): {o[0]:.9g} {o[1]:.9g} {o[2]:.9g}",
        f"margin_voxels_per_side (x y z): {grid.core_lo[0]} {grid.core_lo[1]} {grid.core_lo[2]}"
        f"  margin_fill: {margin_fill}",
        f"neighbour_connectivity: {connectivity}  outside: {outside}  periodic: {periodic or 'none'}",
        "labels: 0=pore 1=solid adjacent to pore 2=interior solid",
        "layout: one integer per line, no header; value n = labels[x,y,z] with"
        " n = z + nz*(y + ny*x) (x slowest, z fastest)",
    ]


def write_palabos_dat(labels: np.ndarray, path: str,
                      header_lines: list[str] | None = None,
                      header_mode: str = "sidecar") -> str | None:
    """Write labels as a one-dimensional Palabos .dat file (one value per line).

    The file holds nx * ny * nz lines, each one ASCII digit followed by '\\n',
    in the order ``n = z + nz * (y + ny * x)`` (x slowest, z fastest). There is
    no header and there are no blank lines. The x-slices are written one after
    another, each from a prebuilt byte buffer (digit, newline, digit, ...), so
    no value is formatted individually.

    Parameters
    ----------
    labels : ndarray of uint8, shape (nx, ny, nz)
        Values must be in 0..9 (here 0, 1, 2).
    path : str
        Output file.
    header_lines : list of str, optional
        Metadata lines (without '#').
    header_mode : {'sidecar', 'none'}
        'sidecar' writes the metadata to ``path + '.info'``; 'none' discards it.
        The .dat file itself never contains a header, since Palabos would read
        it as data.

    Returns
    -------
    str or None
        Path of the sidecar file if one was written.
    """
    if labels.ndim != 3:
        raise ValueError("labels must be 3-D")
    if labels.max(initial=0) > 9:
        raise ValueError("labels must be single digits")
    if header_mode not in ("sidecar", "none"):
        raise ValueError("header_mode must be 'sidecar' or 'none'")
    nx, ny, nz = labels.shape
    header_lines = header_lines or []

    # Per x-slice byte buffer: [d, '\n', d, '\n', ...] with the digits in (y, z) C order.
    buf = np.full(2 * ny * nz, ord("\n"), dtype=np.uint8)
    with open(path, "wb") as fh:
        for x in range(nx):
            buf[0::2] = labels[x].ravel() + ord("0")
            fh.write(buf.tobytes())

    sidecar = None
    if header_mode == "sidecar":
        sidecar = path + ".info"
        with open(sidecar, "w", encoding="utf-8") as fh:
            fh.write("\n".join("# " + ln for ln in header_lines) + "\n")
    return sidecar


def read_palabos_dat(path: str, shape: tuple[int, int, int]) -> np.ndarray:
    """Read a one-dimensional Palabos .dat file back into a (nx, ny, nz) array.

    Use it to check an output file, or to compare one against a reference
    geometry such as ``porous_demo_64_64_64.dat``. Any whitespace between
    values is accepted, as it is by Palabos's ``>>``.

    Parameters
    ----------
    path : str
        .dat file.
    shape : (nx, ny, nz)
        Grid dimensions (not stored in the file).

    Returns
    -------
    ndarray of uint8, shape (nx, ny, nz), indexed [x, y, z].

    Raises
    ------
    ValueError
        If the number of values does not equal nx * ny * nz.
    """
    with open(path, "rb") as fh:
        values = np.array(fh.read().split(), dtype=np.uint8)
    expected = int(np.prod(shape))
    if values.size != expected:
        raise ValueError(f"{path}: {values.size} values, expected {expected} for shape {tuple(shape)}")
    return values.reshape(shape)  # C order: x slowest, z fastest


def summarize(labels: np.ndarray, grid: Grid) -> dict:
    """Count cell types and compute porosity.

    Parameters
    ----------
    labels : ndarray of uint8
    grid : Grid

    Returns
    -------
    dict
        ``counts`` (per label), ``porosity`` (whole grid, fraction of label 0)
        and ``porosity_core`` (packing bounding box only, margin excluded).
    """
    counts = np.bincount(labels.ravel(), minlength=3)[:3]
    core = labels[grid.core_slices()]
    return {
        "counts": {PORE: int(counts[0]), WALL: int(counts[1]), INTERIOR: int(counts[2])},
        "porosity": counts[0] / labels.size,
        "porosity_core": float(np.count_nonzero(core == PORE)) / core.size,
    }


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def _parse_usecols(text: str | None) -> tuple[int, int, int, int] | None:
    """Parse a '--usecols' string such as '1,2,3,4' into a 4-tuple of ints."""
    if text is None:
        return None
    try:
        cols = tuple(int(t) for t in text.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError("--usecols expects 4 comma-separated integers")
    if len(cols) != 4 or min(cols) < 0:
        raise argparse.ArgumentTypeError("--usecols expects 4 non-negative integers (x,y,z,r)")
    return cols  # type: ignore[return-value]


def _axes(text: str) -> str:
    """Validate an axis string made of the letters x, y and z (may be empty)."""
    t = text.lower()
    if any(ch not in "xyz" for ch in t):
        raise argparse.ArgumentTypeError("axes must use only the letters x, y, z")
    return t


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the command-line argument parser."""
    p = argparse.ArgumentParser(
        description="Voxelize a YADE sphere packing (x,y,z,r in µm) into a one-dimensional Palabos "
                    ".dat file (one value per line; 0 = pore, 1 = solid next to pore, 2 = interior solid).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("input", help="particle file (x, y, z, radius per row, in µm)")
    p.add_argument("-o", "--output", default=None,
                   help="output .dat path (default: <input stem>_<nx>_<ny>_<nz>.dat next to the input)")
    p.add_argument("-s", "--voxel-size", type=float, required=True,
                   help="voxel edge length in µm")
    p.add_argument("--margin", type=float, default=0.0,
                   help="padding thickness in µm on each side of the padded axes "
                        "(rounded up to whole voxels)")
    p.add_argument("--margin-axes", type=_axes, default="xyz",
                   help="axes to pad, e.g. 'x' for inlet/outlet reservoirs only")
    p.add_argument("--margin-fill", choices=("pore", "solid"), default="pore",
                   help="phase assigned to margin voxels")
    p.add_argument("-c", "--connectivity", type=int, choices=(6, 18, 26), default=26,
                   help="neighbourhood for the wall test: 6 face, 18 +edge, 26 +corner")
    p.add_argument("--outside", choices=("solid", "pore"), default="solid",
                   help="phase assumed beyond non-periodic grid faces in the wall test")
    p.add_argument("--periodic", type=_axes, default="yz",
                   help="axes treated as periodic in the wall test; pass '' for none")
    p.add_argument("--usecols", default=None,
                   help="zero-based columns of x,y,z,r, e.g. '1,2,3,4' (default: exactly 4 columns)")
    p.add_argument("--skip-bad-rows", action="store_true",
                   help="report and skip malformed rows instead of aborting")
    p.add_argument("--header", choices=("sidecar", "none"), default="sidecar",
                   help="write the metadata header to <output>.info, or not at all "
                        "(the .dat file never contains a header)")
    p.add_argument("--max-voxels", type=float, default=1.0e9,
                   help="abort if the grid would exceed this many voxels")
    return p


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point. Returns a process exit code."""
    args = build_arg_parser().parse_args(argv)
    t0 = time.perf_counter()

    try:
        usecols = _parse_usecols(args.usecols)
        particles, info = read_particles(args.input, usecols=usecols, skip_bad_rows=args.skip_bad_rows)
    except (OSError, ParticleFileError, argparse.ArgumentTypeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    delim = {None: "whitespace", ",": "comma", ";": "semicolon", "\t": "tab"}[info["delimiter"]]
    print(f"Read {info['n_rows']} particles from {args.input} "
          f"(delimiter: {delim}; header: {'yes' if info['header'] else 'no'}"
          f"{'; skipped ' + str(info['n_bad']) + ' bad rows' if info['n_bad'] else ''})")

    try:
        grid = build_grid(particles, args.voxel_size, args.margin, args.margin_axes)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    if grid.n_voxels > args.max_voxels:
        print(f"ERROR: grid {grid.shape} has {grid.n_voxels:.3e} voxels, above --max-voxels "
              f"{args.max_voxels:.3e}. Increase --voxel-size or raise --max-voxels.", file=sys.stderr)
        return 1
    nx, ny, nz = grid.shape
    output = args.output or f"{os.path.splitext(args.input)[0]}_{nx}_{ny}_{nz}.dat"
    rmin, rmax = particles[:, 3].min(), particles[:, 3].max()
    print(f"Particle radii: {rmin:.4g} .. {rmax:.4g} µm; "
          f"bounding box: {np.array2string(grid.bbox_min, precision=4)} .. "
          f"{np.array2string(grid.bbox_max, precision=4)} µm")
    print(f"Grid {nx} x {ny} x {nz} = {grid.n_voxels} voxels; "
          f"radius / voxel size: {rmin / args.voxel_size:.2f} .. {rmax / args.voxel_size:.2f}")
    if rmin / args.voxel_size < 2.0:
        print("WARNING: the smallest spheres are resolved by fewer than 2 voxels per radius; "
              "the geometry will be coarse.", file=sys.stderr)

    solid = voxelize_spheres(particles, grid)
    apply_margin_fill(solid, grid, args.margin_fill)
    labels = classify_solid(solid, args.connectivity, args.outside, args.periodic)
    del solid

    header = make_header(args.input, grid, args.connectivity, args.margin_fill,
                         len(particles), args.outside, args.periodic)
    sidecar = write_palabos_dat(labels, output, header, args.header)

    s = summarize(labels, grid)
    c = s["counts"]
    n = labels.size
    h = grid.voxel_size
    print("\n=== Summary ===")
    print(f"Output file          : {output}  ({n} lines, one value each)"
          + (f"\n Metadata            : {sidecar}" if sidecar else ""))
    print(f"Grid (nx, ny, nz)    : {nx} {ny} {nz}")
    print(f"Voxel size           : {h:g} µm  (Palabos dx = {h * UM_TO_M:.6g} m)")
    print(f"Domain size          : {nx * h:.6g} x {ny * h:.6g} x {nz * h:.6g} µm")
    print(f"Origin               : {grid.origin[0]:.6g} {grid.origin[1]:.6g} {grid.origin[2]:.6g} µm")
    print(f"0 pore               : {c[PORE]:>14d}  ({c[PORE] / n:.4%})")
    print(f"1 solid next to pore : {c[WALL]:>14d}  ({c[WALL] / n:.4%})")
    print(f"2 interior solid     : {c[INTERIOR]:>14d}  ({c[INTERIOR] / n:.4%})")
    print(f"Porosity (all cells) : {s['porosity']:.4f}")
    if grid.core_lo != (0, 0, 0):
        print(f"Porosity (no margin) : {s['porosity_core']:.4f}")
    print(f"Elapsed              : {time.perf_counter() - t0:.1f} s")
    print(f"Palabos              : read into MultiScalarField3D<int>({nx}, {ny}, {nz}) with plb_ifstream >> field")
    return 0


if __name__ == "__main__":
    sys.exit(main())
