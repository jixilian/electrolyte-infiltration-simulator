from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from python.porousmedia.io import load_volume
from python.porousmedia.preprocessing import (
    prepare_singlephase_geometry,
    remove_isolated_pores,
    write_palabos_dat,
)


EXAMPLE_DIR = Path(__file__).resolve().parent


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Prepare the carbonate raw volume as a single-phase Palabos geometry."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=EXAMPLE_DIR / "input" / "grid_25.bin",
        help="480-cubed uint8 raw volume (default: input/grid_25.bin)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Palabos .dat output (default: input/carbonate4Palabos_<N>_<N>_<N>.dat)",
    )
    parser.add_argument(
        "--plot",
        type=Path,
        default=EXAMPLE_DIR / "carbonate_subset_slice.png",
        help="central subset slice image (default: carbonate_subset_slice.png)",
    )
    parser.add_argument("--source-size", type=int, default=480)
    parser.add_argument("--subset-size", type=int, default=250)
    parser.add_argument("--connectivity", choices=(6, 18, 26), type=int, default=6)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.source_size < 2:
        parser.error("--source-size must be at least 2")
    if not 2 <= args.subset_size <= args.source_size:
        parser.error("--subset-size must be between 2 and --source-size")

    volume = load_volume(
        args.input,
        shape=(args.source_size, args.source_size, args.source_size),
        dtype="uint8",
    )
    expected_shape = (args.source_size,) * 3
    if volume.shape != expected_shape:
        parser.error(f"{args.input} has shape {volume.shape}; expected {expected_shape}")

    cleaned, initial_porosity, final_porosity = remove_isolated_pores(
        volume,
        connectivity=args.connectivity,
    )
    subset = cleaned[: args.subset_size, : args.subset_size, : args.subset_size] / 3.0
    geometry = prepare_singlephase_geometry(subset, fast=False)

    output = args.output or (
        args.input.parent
        / f"carbonate4Palabos_{args.subset_size}_{args.subset_size}_{args.subset_size}.dat"
    )
    write_palabos_dat(output, geometry)

    slice_index = args.subset_size // 2 - 1
    args.plot.parent.mkdir(parents=True, exist_ok=True)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots()
    axes.imshow(subset[:, :, slice_index], interpolation="nearest")
    axes.set_title(f"Central subset slice (z={slice_index + 1})")
    figure.savefig(args.plot, bbox_inches="tight")
    plt.close(figure)

    print(f"Porosity: {initial_porosity:.8g} -> {final_porosity:.8g}")
    print(f"Wrote {geometry.shape[0]} x-slices to {output}")
    print(f"Saved central slice to {args.plot}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
