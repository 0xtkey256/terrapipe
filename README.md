# terrapipe

Reproducible geospatial processing pipelines in Python.

> **Learning project** — This repository is built for educational purposes. It is designed to be readable, well-documented, and easy to follow so that anyone interested in geospatial Python can study the code, run the examples, and extend the toolkit as a hands-on exercise.

**terrapipe** provides a lightweight, chainable pipeline API for common remote sensing and spatial analysis tasks — spectral indices, raster I/O, reprojection, clipping, change detection, classification, zonal statistics, and visualization.

## Features

- **Pipeline engine** — chain processing steps with automatic timing and logging
- **Spectral indices** — NDVI, NDWI, SAVI, EVI, NBR out of the box
- **Raster I/O** — read/write GeoTIFF via Rasterio, multi-band stacking
- **Reprojection & resampling** — CRS transforms with configurable methods
- **Clipping** — clip rasters to vector geometries or bounding boxes
- **Change detection** — image differencing, thresholding, dNBR
- **Classification** — threshold-based and supervised (Random Forest, SVM)
- **Zonal statistics** — per-polygon stats from raster data
- **Visualization** — single-band, RGB, comparison, and histogram plots
- **CLI** — `terrapipe info`, `ndvi`, `reproject`, `clip` commands

## Installation

```bash
pip install terrapipe
```

With ML support (scikit-learn for supervised classification):

```bash
pip install "terrapipe[ml]"
```

For development:

```bash
git clone https://github.com/0xtkey256/terrapipe.git
cd terrapipe
pip install -e ".[dev,all]"
```

### System requirements

GDAL must be installed on your system. On macOS:

```bash
brew install gdal
```

On Ubuntu/Debian:

```bash
sudo apt-get install libgdal-dev gdal-bin
```

## Quick start

```python
from terrapipe import Pipeline, PipelineConfig
from terrapipe.io.readers import read_raster
from terrapipe.io.writers import write_raster
from terrapipe.processing.indices import ndvi

cfg = PipelineConfig(work_dir="./data", overwrite=True)

pipe = (
    Pipeline(name="NDVI workflow", config=cfg)
    .add("Read bands", read_raster, paths=["B04.tif", "B08.tif"])
    .add("Compute NDVI", ndvi, red_idx=0, nir_idx=1)
    .add("Save result", write_raster, path="ndvi.tif")
)

result = pipe.run()
# === NDVI workflow (3 steps) ===
#   [1/3] Read bands ... done (0.12s)
#   [2/3] Compute NDVI ... done (0.01s)
#   [3/3] Save result ... done (0.05s)
# === Completed in 0.18s ===
```

## CLI

```bash
# Inspect raster metadata
terrapipe info scene.tif

# Compute NDVI
terrapipe ndvi B04.tif B08.tif -o ndvi.tif

# Reproject
terrapipe reproject input.tif -c EPSG:32633 -o reprojected.tif

# Clip to geometry
terrapipe clip input.tif -g aoi.geojson -o clipped.tif
```

## Examples

See the [`examples/`](examples/) directory:

| Script | Description |
|--------|-------------|
| `01_ndvi_analysis.py` | Basic NDVI computation with synthetic data |
| `02_change_detection.py` | Multi-temporal NDVI change detection |
| `03_land_use_classification.py` | Threshold-based land use classification |

Each example supports `--synthetic` to generate test data without requiring real satellite imagery.

## Learning path

A suggested order for exploring the codebase, from fundamentals to full workflows:

### Step 1 — Understand the building blocks

| Read | What you'll learn |
|------|-------------------|
| `src/terrapipe/core/config.py` | How pipeline configuration works (`PipelineConfig` dataclass, CRS defaults, nodata handling) |
| `src/terrapipe/core/pipeline.py` | The pipeline engine — how steps are chained, executed sequentially, and timed |

Key concept: every processing function has the same signature `fn(data, config, **params) -> data`. This is what makes them composable.

### Step 2 — Raster I/O

| Read | What you'll learn |
|------|-------------------|
| `src/terrapipe/io/readers.py` | How rasters are loaded into memory using Rasterio, the `RasterDataset` class that wraps NumPy arrays with geospatial metadata, multi-band stacking |
| `src/terrapipe/io/writers.py` | Writing GeoTIFF with LZW compression, colormap rasters for classified outputs |

Try it: run `python examples/01_ndvi_analysis.py --synthetic` and inspect the generated `.tif` with `terrapipe info`.

### Step 3 — Spectral indices and raster operations

| Read | What you'll learn |
|------|-------------------|
| `src/terrapipe/processing/indices.py` | Normalised difference formulas (NDVI, NDWI, SAVI, EVI, NBR), safe division handling |
| `src/terrapipe/processing/reproject.py` | CRS reprojection and resampling with `rasterio.warp` |
| `src/terrapipe/processing/clip.py` | Clipping rasters to vector geometries using `rasterio.mask` |

Key concept: all indices use `_normalised_diff()` or `_safe_ratio()` helpers to avoid division-by-zero without introducing NaNs.

### Step 4 — Analysis

| Read | What you'll learn |
|------|-------------------|
| `src/terrapipe/analysis/change_detection.py` | Multi-temporal differencing, binary change masks, dNBR for burn severity |
| `src/terrapipe/analysis/statistics.py` | Per-band stats, zonal statistics with `rasterio.features.geometry_mask`, histograms |
| `src/terrapipe/analysis/classification.py` | Threshold-based classification with `np.digitize`, supervised classification with scikit-learn |

Try it: run `python examples/02_change_detection.py --synthetic` to see deforestation detection in action.

### Step 5 — Visualization and CLI

| Read | What you'll learn |
|------|-------------------|
| `src/terrapipe/viz/maps.py` | Plotting rasters with Matplotlib — percentile stretching for RGB, masked nodata, side-by-side comparisons |
| `src/terrapipe/cli.py` | Building a CLI with Click that composes pipeline steps |

### Step 6 — Testing patterns

| Read | What you'll learn |
|------|-------------------|
| `tests/conftest.py` | Pytest fixtures for synthetic rasters — how to create test data without real satellite imagery |
| `tests/test_indices.py` | Testing numerical correctness (known values, edge cases like division by zero) |
| `tests/test_io.py` | Roundtrip testing (write then read back and compare) |

### Step 7 — Build your own workflow

Once you've explored the codebase, try building a custom pipeline:

```python
from terrapipe import Pipeline, PipelineConfig
from terrapipe.io.readers import read_raster
from terrapipe.processing.indices import ndvi
from terrapipe.analysis.classification import threshold_classify
from terrapipe.io.writers import write_colormap_raster

cfg = PipelineConfig(work_dir="./my_data", overwrite=True)

pipe = (
    Pipeline(name="My workflow", config=cfg)
    .add("Read", read_raster, paths=["red.tif", "nir.tif"])
    .add("NDVI", ndvi, red_idx=0, nir_idx=1)
    .add("Classify", threshold_classify, breaks=[0.0, 0.2, 0.5])
    .add("Save", write_colormap_raster, path="result.tif", colormap={
        0: (165, 42, 42, 255),
        1: (255, 255, 100, 255),
        2: (144, 238, 144, 255),
        3: (0, 100, 0, 255),
    })
)
pipe.run()
```

## Architecture

```
src/terrapipe/
├── core/           # Pipeline engine & config
│   ├── pipeline.py # Pipeline, Step classes
│   └── config.py   # PipelineConfig dataclass
├── io/             # Raster/vector I/O
│   ├── readers.py  # RasterDataset, read_raster, read_vector
│   └── writers.py  # write_raster, write_colormap_raster
├── processing/     # Raster operations
│   ├── indices.py  # NDVI, NDWI, SAVI, EVI, NBR
│   ├── clip.py     # Geometry & bbox clipping
│   └── reproject.py# CRS reprojection & resampling
├── analysis/       # Higher-level analysis
│   ├── change_detection.py  # Differencing, thresholding, dNBR
│   ├── classification.py    # Threshold & supervised classification
│   └── statistics.py        # Raster stats, zonal stats, histograms
├── viz/            # Visualization
│   └── maps.py     # Raster plots, RGB, comparisons, histograms
└── cli.py          # Click CLI
```

Every processing function follows the signature `fn(data, config, **params) -> data`, making it composable with the pipeline engine.

## Testing

```bash
pytest
pytest --cov=terrapipe --cov-report=term-missing
```

## License

MIT
