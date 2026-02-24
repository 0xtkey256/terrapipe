# terrapipe

Reproducible geospatial processing pipelines in Python.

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
