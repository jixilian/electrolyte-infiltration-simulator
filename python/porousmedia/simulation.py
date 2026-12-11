from __future__ import annotations

import os
import shutil
import stat
import subprocess
import tempfile
from pathlib import Path


def run_solver(
    executable: str | Path,
    xml_file: str | Path,
    *,
    working_directory: str | Path | None = None,
    ranks: int = 1,
) -> subprocess.CompletedProcess[str]:
    """Run an existing Palabos executable; this wrapper never builds or edits Palabos."""
    solver = Path(executable).expanduser().resolve()
    config = Path(xml_file).expanduser().resolve()
    if not solver.is_file():
        raise FileNotFoundError(f"Palabos executable does not exist: {solver}")
    if not config.is_file():
        raise FileNotFoundError(f"XML input file does not exist: {config}")
    if ranks < 1:
        raise ValueError("ranks must be positive")
    if ranks > 1 and solver == default_two_phase_executable():
        raise ValueError("the repository's shipped ShanChen binary is serial; use --ranks 1")

    cwd = Path(working_directory).expanduser().resolve() if working_directory else config.parent
    if not cwd.is_dir():
        raise NotADirectoryError(cwd)

    temporary_directory: tempfile.TemporaryDirectory[str] | None = None
    try:
        if not os.access(solver, os.X_OK):
            temporary_directory = tempfile.TemporaryDirectory(prefix="porousmedia-solver-")
            executable_copy = Path(temporary_directory.name) / solver.name
            shutil.copy2(solver, executable_copy)
            executable_copy.chmod(executable_copy.stat().st_mode | stat.S_IXUSR)
            solver = executable_copy

        command = [str(solver), str(config)]
        if ranks > 1:
            launcher = shutil.which("mpirun") or shutil.which("mpiexec")
            if launcher is None:
                raise FileNotFoundError("ranks > 1 requested but mpirun/mpiexec was not found")
            command = [launcher, "-n", str(ranks), *command]
        return subprocess.run(command, cwd=cwd, text=True, check=True)
    finally:
        if temporary_directory is not None:
            temporary_directory.cleanup()


def default_two_phase_executable() -> Path:
    """Return the repository's shipped ShanChen binary without rebuilding it."""
    repository = Path(__file__).resolve().parents[2]
    return repository / "src" / "2-phase_LBM" / "ShanChen"
