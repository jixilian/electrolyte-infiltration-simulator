# Carbonate tortuosity geometry

`main.py` is the Python port of `main.m`. It loads the raw `grid_25.bin` volume,
keeps the largest pore component using 6-connectivity, selects the first
250-by-250-by-250 voxels, saves a central slice image, and writes a labeled
single-phase Palabos geometry. The original `main.m` is retained as a reference.

## Get the input volume

From this directory, download the source volume from the
[Digital Rocks Portal](https://www.digitalrocksportal.org/projects/57/origin_data/287/):

```sh
mkdir -p input
wget -O archive.zip "https://www.digitalrocksportal.org/media/projects/57/archive.zip"
unzip -jo archive.zip 57/origin/287/images/grid_25.bin -d input
rm archive.zip
```

The script expects a 480-by-480-by-480 `uint8` raw volume at `input/grid_25.bin`.

## Run

From the repository root:

```sh
python3 examples/tortuosity_carbonate/main.py
```

Or, from this example directory:

```sh
python3 main.py
```

The defaults produce:

- `input/carbonate4Palabos_250_250_250.dat`
- `carbonate_subset_slice.png`

Use `python3 main.py --help` to see options for the input/output paths,
connectivity, and source/subset sizes. For example, `--subset-size 200` writes
a 200-cubed geometry.
