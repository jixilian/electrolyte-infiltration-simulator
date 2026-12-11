from __future__ import annotations

import argparse
from pathlib import Path

from .io import load_volume
from .postprocessing import process_density_snapshots
from .preprocessing import (
    prepare_multiphase_geometry,
    prepare_singlephase_geometry,
    prepare_tiff_geometry,
    remove_isolated_pores,
    write_palabos_dat,
)
from .simulation import default_two_phase_executable, run_solver
from .video import gifs_to_avi


def _shape(values: list[int] | None) -> tuple[int, int, int] | None:
    if values is None:
        return None
    return values[0], values[1], values[2]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="porousmedia")
    commands = parser.add_subparsers(dest="command", required=True)

    array = commands.add_parser("preprocess-array", help="convert a 3-D array to Palabos .dat")
    array.add_argument("input", type=Path)
    array.add_argument("output", type=Path)
    array.add_argument("--shape", nargs=3, type=int, metavar=("Y", "X", "Z"))
    array.add_argument("--dtype", default="uint8", help="raw input dtype (default: uint8)")
    array.add_argument("--variable", help="3-D variable name when reading a .mat file")
    array.add_argument("--mode", choices=("multiphase", "singlephase"), default="multiphase")
    array.add_argument("--mesh", action="store_true", help="insert the optional wetting mesh layer")
    array.add_argument("--fast", action="store_true", help="write raw labels without interface labeling")
    array.add_argument("--connectivity", choices=(6, 18, 26), type=int)

    tiff = commands.add_parser("preprocess-tiff", help="convert a TIFF slice stack to Palabos .dat")
    tiff.add_argument("directory", type=Path)
    tiff.add_argument("output", type=Path)
    tiff.add_argument("--pattern", default="*.tif")
    tiff.add_argument(
        "--positive-is-solid",
        action="store_true",
        help="treat positive TIFF pixels as solid instead of createDAT's zero-is-solid convention",
    )

    two_phase = commands.add_parser("run-two-phase", help="run an existing ShanChen executable")
    two_phase.add_argument("xml", type=Path)
    two_phase.add_argument("--executable", type=Path, default=default_two_phase_executable())
    two_phase.add_argument("--cwd", type=Path)
    two_phase.add_argument("--ranks", type=int, default=1)

    permeability = commands.add_parser("run-permeability", help="run an existing one-phase solver")
    permeability.add_argument("executable", type=Path)
    permeability.add_argument("xml", type=Path)
    permeability.add_argument("--cwd", type=Path)
    permeability.add_argument("--ranks", type=int, default=1)

    postprocess = commands.add_parser("postprocess", help="calculate saturation/front from VTI snapshots")
    postprocess.add_argument("directory", type=Path)
    postprocess.add_argument("--csv", type=Path)
    postprocess.add_argument("--fluid-geometries", action="store_true")
    postprocess.add_argument("--skeleton-at-breakthrough", action="store_true")
    postprocess.add_argument("--array-name", default="Density")

    clean = commands.add_parser("clean-pores", help="retain the largest connected pore component")
    clean.add_argument("input", type=Path)
    clean.add_argument("output", type=Path)
    clean.add_argument("--shape", nargs=3, type=int, required=True, metavar=("Y", "X", "Z"))
    clean.add_argument("--dtype", default="uint8")
    clean.add_argument("--connectivity", choices=(6, 18, 26), type=int, default=6)

    video = commands.add_parser("gif-video", help="convert ordered GIF snapshots to MJPEG AVI")
    video.add_argument("directory", type=Path)
    video.add_argument("output", type=Path)
    video.add_argument("--pattern", default="rho_f1_y_0*.gif")
    video.add_argument("--frame-rate", type=int, default=50)
    video.add_argument("--ffmpeg", default="ffmpeg")

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "preprocess-array":
        volume = load_volume(
            args.input,
            shape=_shape(args.shape),
            dtype=args.dtype,
            variable=args.variable,
        )
        if args.connectivity is not None:
            volume, before, after = remove_isolated_pores(volume, args.connectivity)
            print(f"Porosity: {before:.8g} -> {after:.8g}")
        if args.mode == "multiphase":
            geometry = prepare_multiphase_geometry(volume, mesh=args.mesh)
        else:
            geometry = prepare_singlephase_geometry(volume, fast=args.fast)
        write_palabos_dat(args.output, geometry)
        print(f"Wrote {geometry.shape[0]} x-slices to {args.output}")
    elif args.command == "preprocess-tiff":
        geometry = prepare_tiff_geometry(
            args.directory,
            args.output,
            pattern=args.pattern,
            solid_if_zero=not args.positive_is_solid,
        )
        print(f"Wrote {geometry.shape[0]} x-slices to {args.output}")
    elif args.command in {"run-two-phase", "run-permeability"}:
        run_solver(
            args.executable,
            args.xml,
            working_directory=args.cwd,
            ranks=args.ranks,
        )
    elif args.command == "postprocess":
        results = process_density_snapshots(
            args.directory,
            output_csv=args.csv,
            write_fluid_geometries=args.fluid_geometries,
            skeleton_at_breakthrough=args.skeleton_at_breakthrough,
            array_name=args.array_name,
        )
        for result in results:
            print(
                f"{result.file.name}: Sw={result.wetting_saturation:.8g}, "
                f"front_x={result.nonwetting_front}"
            )
    elif args.command == "clean-pores":
        volume = load_volume(args.input, shape=_shape(args.shape), dtype=args.dtype)
        cleaned, before, after = remove_isolated_pores(volume, args.connectivity)
        write_palabos_dat(args.output, prepare_singlephase_geometry(cleaned))
        print(f"Porosity: {before:.8g} -> {after:.8g}")
        print(f"Wrote geometry to {args.output}")
    elif args.command == "gif-video":
        print(
            gifs_to_avi(
                args.directory,
                args.output,
                pattern=args.pattern,
                frame_rate=args.frame_rate,
                ffmpeg=args.ffmpeg,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
