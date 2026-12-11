# Python workflow

The Python package in `python/porousmedia` keeps the source workflow's file handoffs:

1. Load a raw, NumPy, MATLAB, or TIFF volume and optionally retain its largest pore component.
2. Label geometry and write the Palabos text `.dat` file.
3. Run the existing C++ two-phase or one-phase executable from an XML input. The Python wrapper does not rebuild or modify Palabos.
4. Read `rho_f1*.vti`, calculate wetting saturation and the non-wetting front, and optionally export single-phase geometry files or a first breakthrough path.

The installed two-phase executable is the repository's prebuilt `src/2-phase_LBM/ShanChen`. No Python bindings are used; communication remains file-based. There is no prebuilt one-phase `permeability` executable in this repository, so `run-permeability` requires its path. The Python package does not compile either solver.

## Install and run

From the repository root:

```sh
python3 -m pip install -r python/requirements.txt
PYTHONPATH=python python3 -m porousmedia --help
```

Convert a MATLAB-compatible raw volume (shape arguments are in the volume's native MATLAB order):

```sh
PYTHONPATH=python python3 -m porousmedia preprocess-array input/rock.raw input/rock.dat \
  --shape 500 500 500 --dtype uint8 --mode multiphase --mesh
```

`preprocess-tiff` ports `createDAT.m`'s default rule (zero-valued pixels are solid; positive pixels are pore). Use `--positive-is-solid` for the `mat2dat_4lbm.m` convention instead.

Run the existing two-phase solver with an XML file whose tags match `ShanChen.cpp`:

```sh
PYTHONPATH=python python3 -m porousmedia run-two-phase examples/1_two_phase_template_explanation/input_sc.xml
```

The project's Palabos XML files are top-level XML fragments containing sibling parameter elements; do not wrap them in an extra root element. The geometry path and output directory are interpreted by the C++ solver relative to its process working directory. Supply `--cwd` when that differs from the XML directory. The shipped executable lacks its execute bit, so the wrapper runs a temporary executable copy and leaves the repository binary unchanged. To run the one-phase stage, provide the existing executable explicitly:

```sh
PYTHONPATH=python python3 -m porousmedia run-permeability /path/to/permeability input_rel_perm.xml
```

Post-process an output directory:

```sh
PYTHONPATH=python python3 -m porousmedia postprocess src/2-phase_LBM/tmp \
  --fluid-geometries --skeleton-at-breakthrough
```

The command writes `Sw.csv`; optional fluid geometry files and `breakthrough.csv` are written beside the VTI snapshots. `python -m porousmedia preprocess-array`, `preprocess-tiff`, `run-two-phase`, `run-permeability`, `postprocess`, and `clean-pores` are separate stages rather than an all-in-one driver.

## MATLAB/Octave mapping

| MATLAB/Octave construct or stage | Python equivalent or port status | Notes |
|---|---|---|
| `.m` function files, `addpath`, script workspace | `python/porousmedia` modules and package CLI | Modules retain preprocessing, solver, and postprocessing responsibilities. |
| `fopen`/`fread` of `uint8`/`int16` raw volumes | `numpy.fromfile` and `reshape(..., order="F")` | `--shape` is required; the Fortran reshape preserves MATLAB's raw volume ordering. |
| `imread` + `dir` + `struct2cell` TIFF stacks | Pillow and lexically sorted `Path.glob` | Grayscale slices must have matching 2-D shapes; this replaces MATLAB's directory-struct conversion. |
| `bwconncomp` with 6/18/26 connectivity | `scipy.ndimage.label` with explicit 3-D structures | The largest pore component is retained. The source's porosity denominator is hardcoded to `500^3`; the port uses actual voxel count. |
| `circshift` over 26 neighbors | `numpy.roll` over in-plane axes and adjacent slices | The source wraps at in-plane edges; its two-subscript indexing omits one previous-slice neighbor, which is preserved. |
| `find`, logical indexing, `cellfun`, `numel`, `sort` | NumPy masks, `flatnonzero`, `count_nonzero`, `bincount`, and sorting | Python uses zero-based coordinates internally. |
| `int16`, `uint8`, `typecast` | NumPy dtypes and `numpy.frombuffer` | VTI endianness and the declared scalar type are honored. |
| `fprintf('%i\\n', matrix)` | Per-slice `ravel(order="F")` and text writes | This preserves MATLAB column-major value order in Palabos `.dat` input. |
| `reshape` / `permute` | `reshape(order="F")` / `numpy.transpose` | VTK's x-fastest storage is reshaped to `(x, y, z)` with Fortran order. |
| `xmlread` / `xml2struct` | `xml.etree.ElementTree` | The original helper calls MATLAB `xmlread`; that helper is unavailable in tested Octave 6.4. |
| `base64decode` + binary VTI payload | Python `base64` plus `numpy.frombuffer` | Supports VTK's separately base64-encoded length header and payload segments. |
| `csvwrite` / `dlmwrite` | `numpy.savetxt` or standard text I/O | `Sw.csv` remains one row, one wetting-saturation value per snapshot; no active `dlmwrite` call was found. |
| `str2num`, `sprintf`, `movefile` | `int`/`float` parsing, f-strings, and `Path.replace` | Parsing is explicit and file operations are path-based. |
| `ind2sub` / `sub2ind` | `numpy.unravel_index` / `numpy.ravel_multi_index` | Use `order="F"` when matching MATLAB linear indices. |
| `bwdist` | `scipy.ndimage.distance_transform_edt` | Equivalent Euclidean distance transform; optional spacing must be supplied for anisotropic voxels. |
| `VideoWriter` | Pillow first-frame extraction and external FFmpeg | `gifs_to_avi` preserves lexical order and the source's 50-fps intent. |
| `Skeleton3D` / `Skel2Graph3D` / `Graph2Skel3D` / custom `dijkstra` | `skimage.morphology.skeletonize(method="lee")` plus SciPy sparse shortest path | The optional path uses 26-neighbor Euclidean weights; the original MATLAB graph-node/link decomposition and pore/throat exports are not reproduced exactly. |
| `contourc` and `C2xyz` | `skimage.measure.find_contours` and explicit row/column coordinates | The contact-angle scripts' contour endpoint matching and hand-built normals remain a numerical porting task. |
| `imagesc`, `plot3`, `patch`, `isosurface`, `isocaps`, `isonormals`, `camlight` | Matplotlib 2-D/3-D plotting; `skimage.measure.marching_cubes` for surfaces | A headless 2-D density-slice plot is included; interactive 3-D figures are not ported. |
| `rng` / `rand` mixed-wettability assignment | NumPy `Generator` | The generator algorithm differs from MATLAB's, so the same seed does not promise identical random assignments. |
| `save` / `load` | `scipy.io.loadmat`/`savemat` for v7 MAT files; NumPy `.npy` for new data | The optional pore/throat stage saves `Pores.mat` and `Throats.mat`; equivalent graph-structure exports are not yet ported. MATLAB v7.3/HDF5 MAT inputs require `h5py`, which is not needed by the active Python path. |
| `tic` / `toc`, `disp`, `clear` | `time`/CLI output and normal Python scope | Timing and workspace cleanup are not computational stages. |

No Octave-only language syntax was found in the workflow; the source uses MATLAB-compatible syntax and functions. Octave's `image` package must be loaded (`pkg load image`) for the original `bwconncomp` stage; the Python port uses SciPy instead.

## Numerical and compatibility notes

- MATLAB arrays and XML fluid bounds are one-based; Python array indices are zero-based. XML values are passed through unchanged to the C++ program, which performs its own coordinate handling.
- Geometry conversion retains the source's periodic `circshift` edge behavior, the two inlet/two outlet blank slices used by `mat2dat_4lbm` and `createDAT`, and no padding in `mat2dat_4lbm_singlephase`'s labeled mode. The MATLAB neighbor code omits the prior-slice center because it indexes 3-D arrays with two subscripts; the Python port keeps that quirk for matching `.dat` output. The single-phase fast mode is serialized by its intended z-slice axis; this avoids the source's non-cubic loop-count bug.
- `read_save_fluids.m` removes the first two and last three x slices, maps densities `+/-0.4` to solid/zero, and computes `Sw = 1 - count(rho > 1)/count(rho != 0)` after that masking. The Python postprocessor uses the same masked-fluid denominator.
- The source solver has no Python bindings. The shipped two-phase binary can be called directly; the repository contains no one-phase binary and the external raw example volumes are absent. A full numerical solver comparison therefore depends on supplying the same geometry, XML, and one-phase executable.
- The shipped two-phase binary completed a one-step, 7x4x4 smoke run and produced `rho1_*.vti`; it has no dynamically linked MPI library, so use one rank for that binary. `mpicxx` is Open MPI 4.1.2, but the Python package itself does not use `mpi4py`.
- The host compiler is GCC/G++ 11.4.0. No Palabos sources or build products were changed, and neither solver was rebuilt.
- Python 3.10.12 packages checked in the `/usr/bin/python3` runtime: NumPy 2.2.6, SciPy 1.15.3, scikit-image 0.25.2, Matplotlib 3.10.9, Pillow 12.3.0, and mpi4py 4.1.2. `pytest` 9.2.0 is present for tests. FFmpeg 4.4.2 is available for AVI output. scikit-image was the only missing direct dependency and was installed in both `/usr/bin/python3` and the Pylance-selected environment. `mpi4py` is already installed but is not a package dependency for this file-based integration.
- Octave 6.4.0 and `octave-image` 2.12.0 are installed. The original `xml2struct.m` calls MATLAB's `xmlread`, which is not available in the tested Octave environment; consequently the original VTI-reading script could not be run end to end. The density-to-saturation formula was also checked in Octave using the same decoded small-run array.
- The source includes custom contact-angle and pore/throat plotting routines. They are identified in the mapping but are not claimed as numerically equivalent here; compare those outputs independently before using them for quantitative analysis.
- The two-phase C++ source writes VTI and GIF outputs. The shipped binary uses the older `rho1_*.vti` naming while the current MATLAB script expects `rho_f1*.vti`; the Python postprocessor accepts both. It can also create AVI from GIF snapshots; it does not change or rebuild the C++ solver.
