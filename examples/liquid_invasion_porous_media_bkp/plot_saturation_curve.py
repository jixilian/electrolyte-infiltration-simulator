from __future__ import annotations

import argparse
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np


_CURRENT_NAME = re.compile(r"rho_f1_(\d+)_(\d+)$")
_LEGACY_NAME = re.compile(r"rho1_(\d+)$")


def _read_fluids(xml_path: Path) -> dict[str, float]:
    text = xml_path.read_text(encoding="utf-8")
    text = re.sub(r"<\?xml[^?]*\?>", "", text, count=1)
    root = ET.fromstring(f"<simulation>{text}</simulation>")
    names = ("rho_f1_i", "rho_f2_i", "rho_f2_f", "drho_f2")
    values: dict[str, float] = {}
    for name in names:
        value = root.findtext(f"fluids/{name}")
        if value is None:
            raise ValueError(f"{xml_path} is missing fluids/{name}")
        values[name] = float(value)
    return values


def _snapshot_run_and_iteration(path: Path) -> tuple[int, int]:
    current = _CURRENT_NAME.fullmatch(path.stem)
    if current:
        return int(current.group(1)), int(current.group(2))
    legacy = _LEGACY_NAME.fullmatch(path.stem)
    if legacy:
        return int(legacy.group(1)), 0
    raise ValueError(f"unrecognized density snapshot name: {path.name}")


def build_saturation_curve(xml_path: Path, output_dir: Path) -> tuple[Path, Path]:
    snapshots = sorted(output_dir.glob("rho_f1*.vti"), key=lambda path: path.name)
    if not snapshots:
        snapshots = sorted(output_dir.glob("rho1_*.vti"), key=lambda path: path.name)
    if not snapshots:
        raise FileNotFoundError(f"no rho_f1*.vti or rho1_*.vti files in {output_dir}")

    saturation_path = output_dir / "Sw.csv"
    saturation = np.atleast_1d(np.loadtxt(saturation_path, delimiter=",")).astype(float)
    if saturation.size != len(snapshots):
        raise ValueError(
            f"{saturation_path} has {saturation.size} values for {len(snapshots)} snapshots"
        )

    fluids = _read_fluids(xml_path)
    step = fluids["drho_f2"]
    initial = fluids["rho_f2_i"]
    final = fluids["rho_f2_f"]
    if step <= 0 or initial < final:
        raise ValueError("drho_f2 must be positive and rho_f2_i must be >= rho_f2_f")
    interval_count = (initial - final) / step
    if not np.isclose(interval_count, round(interval_count)):
        raise ValueError("rho_f2_i - rho_f2_f must be a non-negative multiple of drho_f2")
    run_count = int(interval_count + 1)

    final_snapshot_by_run: dict[int, tuple[int, float]] = {}
    for path, wetting_saturation in zip(snapshots, saturation):
        run, iteration = _snapshot_run_and_iteration(path)
        previous = final_snapshot_by_run.get(run)
        if previous is None or iteration >= previous[0]:
            final_snapshot_by_run[run] = iteration, float(wetting_saturation)

    expected_runs = set(range(1, run_count + 1))
    if set(final_snapshot_by_run) != expected_runs:
        raise ValueError(
            "expected one final density snapshot for every pressure run "
            f"1..{run_count}; found runs {sorted(final_snapshot_by_run)}"
        )

    runs = np.arange(1, run_count + 1)
    rho_f2 = initial - (runs - 1) * step
    rho_f2[0] += 0.02
    capillary_pressure = (fluids["rho_f1_i"] - rho_f2) / 3.0
    wetting_saturation = np.array(
        [final_snapshot_by_run[run][1] for run in runs],
        dtype=float,
    )
    curve = np.column_stack((runs, capillary_pressure, wetting_saturation))

    csv_path = output_dir / "Sw_Pc.csv"
    np.savetxt(
        csv_path,
        curve,
        delimiter=",",
        header="run,Pc_lattice,Sw",
        comments="",
        fmt=("%d", "%.12g", "%.12g"),
    )

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots()
    axes.plot(capillary_pressure, wetting_saturation, marker="o")
    axes.set_xlabel("Capillary pressure (lattice units)")
    axes.set_ylabel("Wetting saturation, Sw")
    axes.grid(True)
    figure.savefig(output_dir / "Sw_Pc.png", bbox_inches="tight")
    plt.close(figure)
    return csv_path, output_dir / "Sw_Pc.png"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Pair postprocessed Sw values with pressure steps from the XML input."
    )
    parser.add_argument("xml", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args(argv)
    csv_path, plot_path = build_saturation_curve(args.xml, args.output_dir)
    print(f"Wrote {csv_path}")
    print(f"Wrote {plot_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
