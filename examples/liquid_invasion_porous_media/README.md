# Liquid invasion into a porous material

This self-contained example replaces a straight channel with a reproducible,
correlated synthetic pore structure. It uses the existing Palabos two-phase
executable, driven by [`input.xml`](./input.xml), and the Python postprocessor.
It does **not** require the unavailable `grid_25.bin` file or any downloaded
micro-CT dataset. The synthetic volume is a training geometry, not a measured
rock sample.

The teaching case treats **fluid 1 as the invading non-wetting liquid** and
**fluid 2 as the resident wetting phase**. That matches the current
postprocessor's convention: values of `rho_f1 > 1` count as non-wetting, and
the reported wetting saturation is their complement. If the physical liquid
you want to model is the wetting phase, change the phase assignment and verify
the saturation definition before interpreting the curve.

## 1. Generate the porous geometry

From the repository root, run:

```sh
/usr/bin/python3 examples/liquid_invasion_porous_media/make_demo_geometry.py
```

The generator creates a 64-cubed Gaussian-correlated random field, thresholds
it to about 38% pore space, retains the largest 6-connected pore component,
and verifies that this component spans the x direction. The seed defaults to
zero, making the geometry reproducible. The generated data is:

- `examples/liquid_invasion_porous_media/input/porous_demo_64_64_64.dat`:
  the Palabos geometry. Value `0` is pore space, `1` is solid adjacent to a
  pore, and `2` is interior solid. Each emitted plane is a Palabos x-slice.

Optional generator controls include `--size`, `--porosity`, `--correlation`,
and `--seed`; if the largest pore component does not span x, the generator
stops with an error instead of creating an unusable inlet-to-outlet case.
Generated input and simulation output directories are ignored by this
example's Git rules.

The XML file refers to the geometry by a path relative to the solver's working
directory, not relative to the XML file. The cubic geometry is 64 x 64 x 64,
so no axis permutation changes the listed dimensions.

## 2. Understand the simulation setup

The XML input is a fragment with top-level sibling elements, matching the
project's Palabos reader. Do not wrap it in another XML element.

| XML field | Example value | Meaning |
|---|---:|---|
| `geometry/file_geom` | relative `.dat` path | Integer-tagged pore/solid geometry read by the C++ solver. |
| `geometry/size` | 64 x 64 x 64 | Lattice dimensions, in x/y/z order. The solver advances along x. |
| `geometry/per/*` | `false` | Disable periodic wraparound on each axis; use periodicity only when it matches the intended physical sample. |
| `init/fluid1` | x=1..2 | Initial inlet slab of the invading phase; y/z span the cross-section. |
| `init/fluid2` | x=3..64 | Initial resident phase filling the rest of the pore space. |
| `Gc` | 0.9 | Fluid-fluid cohesion strength; it controls phase separation/interfacial tension in lattice units. |
| `omega_f1`, `omega_f2` | 1 | BGK relaxation rates; the lattice kinematic viscosity is `(1/omega - 0.5)/3` for this D3Q19 model. |
| `force_f1`, `force_f2` | 0 | Body-force terms. This example uses the solver's pressure boundaries instead. |
| `G_ads_f1_s1` | -0.4 | Fluid-1/solid interaction for geometry tag 1. Calibrate this against a static contact-angle test before quantitative use. |
| `G_ads_f1_s2..s4` | -0.4 | Interaction values for other tagged wall classes; the generated geometry only uses solid tags 1 and 2, so these are not active here. |
| `rho_f1`, `rho_f2` | 2 | Initial component densities in the pore domain. |
| `pressure_bc` | `true` | Apply the inlet/outlet pressure boundary treatment. |
| `rho_f1_i` | 2 | Fixed fluid-1 inlet density. |
| `rho_f2_i`, `rho_f2_f` | 2, 1.5 | Starting and ending fluid-2 outlet densities for the capillary-pressure sweep. |
| `drho_f2` | 0.1 | Outlet-density decrement between pressure runs; the range must be an integer number of decrements. |
| `rho_d` | 0.06 | Dissolved density used by the multiphase model. |
| `convergence` | 1e-5 | Relative density-change threshold used by the solver. |
| `it_max` | 3000 | Maximum iterations at each pressure step. Check the log: a max-iteration stop is not a converged state. |
| `it_conv`, `it_info` | 200, 500 | How often to check convergence and print progress. |
| `it_gif` | 1000 | GIF output interval. |
| `it_vtk` | 3000 | VTI output interval. Setting it equal to `it_max` keeps the final-state curve compact; the solver also writes a final VTI on a stop. |
| `rho_vtk` | `false` | Write fluid-1 VTI only; this is sufficient for the saturation and front calculations here. |
| `save_sim` | `false` | Do not write large restart lattices. |
| `print_geom`, `print_stl` | `false` | Disable optional initial geometry/STL outputs. |

The executable also adds `0.02` to the first run's outlet `rho_f2`. This is a
hard-coded source behavior, so the first pressure point is slightly offset
from the later evenly spaced points.

## 3. Run the two-phase solver

From the repository root:

```sh
mkdir -p examples/liquid_invasion_porous_media/output
PYTHONPATH=python /usr/bin/python3 -m porousmedia run-two-phase \
  examples/liquid_invasion_porous_media/input.xml \
  --cwd examples/liquid_invasion_porous_media --ranks 1
```

The Python wrapper calls the existing serial `ShanChen` binary; it does not
rebuild or modify Palabos. One run corresponds to one capillary-pressure step.
For these XML values the solver requests six steps. A 64-cubed run is intended
for learning the file flow; increase the lattice size and iteration limit only
after it works. Do not enable restart saves or more frequent VTI output unless
needed.

## 4. Post-process saturation and breakthrough

```sh
PYTHONPATH=python /usr/bin/python3 -m porousmedia postprocess \
  examples/liquid_invasion_porous_media/output --skeleton-at-breakthrough
```

The postprocessor reads the fluid-1 `Density` array from each VTI, removes two
inlet and three outlet x-slices, and treats `+/-0.4` as non-fluid boundary
markers. On the remaining volume it calculates:

\[
S_w = 1 - \frac{N(\rho_{f1} > 1)}{N(\rho_{f1} \ne 0)}
\]

Thus `Sw.csv` contains one wetting-saturation value per VTI snapshot, in
filename order. With the output interval above, there should be one final
snapshot per pressure run. The shipped older binary names these
`rho1_00000001.vti`, etc.; the current source names them
`rho_f1_001_00030000.vti`, with both run and iteration encoded. The Python
postprocessor accepts both conventions.

To turn those values into a capillary-pressure curve, run:

```sh
/usr/bin/python3 examples/liquid_invasion_porous_media/plot_saturation_curve.py \
  examples/liquid_invasion_porous_media/input.xml \
  examples/liquid_invasion_porous_media/output
```

This writes `Sw_Pc.csv` (`run`, `Pc_lattice`, `Sw`) and `Sw_Pc.png`. The
pressure step is read from the snapshot's run number and the XML settings:

\[
\rho_{f2}(r) = \rho_{f2,i} - (r-1)\,d\rho_{f2},\qquad
\Delta P_\mathrm{lattice}(r) =
\frac{\rho_{f1,i} - \rho_{f2}(r)}{3}
\]

The first run's `rho_f2` includes the source's `+0.02` adjustment. These are
lattice-unit pressures, not Pa. `Sw.csv` itself contains no pressure column;
the companion script pairs it with the pressure run and selects the last VTI
iteration within each run.

### Tortuosity at breakthrough

With `--skeleton-at-breakthrough`, the postprocessor checks for the first
snapshot whose non-wetting front spans the cropped x-domain. It skeletonizes
the `rho_f1 > 1` mask, builds a 26-neighbor graph with Euclidean voxel-edge
weights, and uses Dijkstra's algorithm to find the shortest skeleton path
between the two x-faces. `breakthrough.csv` has two comma-separated values,
without a header:

1. `tau = path_length / Lx`, the path tortuosity.
2. `path_length`, in voxel-length units.

For this example the postprocessor crops five x-slices, so `Lx = 59`. A
straight path is approximately 1; a winding path is larger. If breakthrough
does not occur, or the thinned mask does not connect both faces, no
`breakthrough.csv` is written.

This is a **geometric tortuosity of the simulated invading-phase path**, not a
diffusive tortuosity derived from effective diffusivity. It is also an
approximation: the Python port uses Lee skeletonization and a shortest
26-neighbor path, which is not identical to the original MATLAB
`Skeleton3D`/`Skel2Graph3D` measurement. Voxel spacing is assumed isotropic.

## 5. Files at a glance

| File | What it represents / what uses it |
|---|---|
| `make_demo_geometry.py` | Deterministic correlated random-field generator and geometry preprocessor. |
| `input/porous_demo_64_64_64.dat` | Generated Palabos geometry read by `ShanChen`. |
| `input.xml` | Geometry, phase initialization, fluid properties, pressure sweep, and output controls. |
| `output/rho*_*.vti` | Three-dimensional fluid-1 density snapshots used for `Sw`, front position, and breakthrough. |
| `output/rho_f2*.vti` | Optional fluid-2 density snapshots; disabled by this tutorial's `rho_vtk=false`. |
| `output/*.gif` | Cross-section visualizations at the configured GIF interval. |
| `output/Sw.csv` | Saturation values, one per VTI snapshot; no pressure or run header. |
| `output/Sw_Pc.csv`, `output/Sw_Pc.png` | Pressure-paired saturation data and its plot. |
| `output/breakthrough.csv` | Tortuosity and shortest-path length, written only on detected breakthrough. |

This workflow estimates saturation from the source's density thresholds. For
quantitative results, replace the synthetic field with segmented experimental
data, calibrate wettability/contact angle, verify convergence, check
finite-size effects, and validate the density-to-phase interpretation against
the physical system.
