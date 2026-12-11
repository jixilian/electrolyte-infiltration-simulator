from __future__ import annotations

import argparse
from pathlib import Path
import sys, os

import numpy as np
from scipy.ndimage import gaussian_filter


#PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = "/home/jxlian/opt/MultiphasePorousMediaPalabos_python"
print(f"PROJECT_ROOT: {PROJECT_ROOT}")
sys.path.insert(0, str(PROJECT_ROOT))

from python.porousmedia.preprocessing import (
    prepare_singlephase_geometry,
    remove_isolated_pores,
    write_palabos_dat,
)


EXAMPLE_DIR = Path(__file__).resolve().parent
CURRENT_DIR = os.getcwd()
print(f"CURRENT_DIR: {CURRENT_DIR}")

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate a reproducible correlated synthetic pore geometry."
    )
    parser.add_argument("--size", type=int, default=64, help="cubic lattice size (default: 64)")
    parser.add_argument(
        "--porosity",
        type=float,
        default=0.38,
        help="target pore fraction before connected-component cleanup",
    )
    parser.add_argument(
        "--correlation",
        type=float,
        default=2.0,
        help="Gaussian-field correlation length in voxels",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.size < 2:
        parser.error("--size must be at least 2")
    if not 0 < args.porosity < 1:
        parser.error("--porosity must be between 0 and 1")
    if args.correlation <= 0:
        parser.error("--correlation must be positive")

    shape = (args.size, args.size, args.size)
    random_field = np.random.default_rng(args.seed).standard_normal(shape)
    correlated_field = gaussian_filter(
        random_field,
        sigma=args.correlation,
        mode="reflect",
    )
    threshold = np.quantile(correlated_field, args.porosity)
    raw_geometry = np.where(correlated_field <= threshold, 0, 1).astype(np.uint8)
    geometry, initial_porosity, connected_porosity = remove_isolated_pores(
        raw_geometry,
        connectivity=6,
    )
    palabos_geometry = prepare_singlephase_geometry(geometry)
    if not (palabos_geometry[0] == 0).any() or not (palabos_geometry[-1] == 0).any():
        parser.error(
            "the largest 6-connected pore component does not span Palabos x; "
            "try a higher porosity, a different seed, or a larger size"
        )

    output = args.output or (
        #EXAMPLE_DIR / "input" / f"porous_demo_{args.size}_{args.size}_{args.size}.dat"
        f"{CURRENT_DIR}/input/porous_demo_{args.size}_{args.size}_{args.size}.dat"

    )
    write_palabos_dat(output, palabos_geometry)
    print(f"Seed: {args.seed}")
    print(f"Porosity after thresholding/cleanup: {initial_porosity:.6g} -> {connected_porosity:.6g}")
    print(f"Generated x-spanning geometry: {palabos_geometry.shape}")
    print(f"Wrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
