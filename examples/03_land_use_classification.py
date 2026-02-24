#!/usr/bin/env python3
"""Example: Simple land use classification from NDVI thresholds.

Classifies pixels into:
  0 = Water / bare soil  (NDVI < 0)
  1 = Sparse vegetation  (0 <= NDVI < 0.2)
  2 = Moderate vegetation (0.2 <= NDVI < 0.5)
  3 = Dense vegetation    (NDVI >= 0.5)

Usage
-----
    python 03_land_use_classification.py --synthetic
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description="Land use classification")
    parser.add_argument("--red", help="Red band path")
    parser.add_argument("--nir", help="NIR band path")
    parser.add_argument("--synthetic", action="store_true")
    args = parser.parse_args()

    from terrapipe import Pipeline, PipelineConfig
    from terrapipe.io.readers import read_raster
    from terrapipe.io.writers import write_colormap_raster
    from terrapipe.processing.indices import ndvi
    from terrapipe.analysis.classification import threshold_classify
    from terrapipe.analysis.statistics import raster_stats
    from terrapipe.viz.maps import plot_raster

    work_dir = Path(".")
    cfg = PipelineConfig(work_dir=work_dir, overwrite=True)

    if args.synthetic:
        import rasterio
        from rasterio.crs import CRS
        from rasterio.transform import from_bounds

        np.random.seed(42)
        h, w = 256, 256
        transform = from_bounds(11.0, 47.0, 12.0, 48.0, w, h)
        profile = {
            "driver": "GTiff",
            "dtype": "float32",
            "width": w,
            "height": h,
            "count": 1,
            "crs": CRS.from_epsg(4326),
            "transform": transform,
        }

        y, x = np.mgrid[0:h, 0:w]
        dense_veg = ((x - 100) ** 2 + (y - 100) ** 2) < 60**2
        moderate_veg = (((x - 100) ** 2 + (y - 100) ** 2) < 90**2) & ~dense_veg
        water = ((x - 200) ** 2 + (y - 200) ** 2) < 30**2

        red = np.full((h, w), 600, dtype=np.float32)
        nir = np.full((h, w), 700, dtype=np.float32)
        red[dense_veg] = 200
        nir[dense_veg] = 3000
        red[moderate_veg] = 400
        nir[moderate_veg] = 1500
        red[water] = 300
        nir[water] = 100

        red += np.random.normal(0, 15, (h, w)).astype(np.float32)
        nir += np.random.normal(0, 30, (h, w)).astype(np.float32)

        red_path = work_dir / "synth_red.tif"
        nir_path = work_dir / "synth_nir.tif"
        with rasterio.open(red_path, "w", **profile) as dst:
            dst.write(red, 1)
        with rasterio.open(nir_path, "w", **profile) as dst:
            dst.write(nir, 1)
    else:
        if not args.red or not args.nir:
            parser.error("Provide --red and --nir, or use --synthetic")
        red_path, nir_path = Path(args.red), Path(args.nir)

    # Build pipeline
    CLASS_NAMES = {0: "Water/Bare", 1: "Sparse", 2: "Moderate", 3: "Dense"}
    COLORMAP = {
        0: (165, 42, 42, 255),   # brown
        1: (255, 255, 100, 255), # light yellow
        2: (144, 238, 144, 255), # light green
        3: (0, 100, 0, 255),     # dark green
        255: (0, 0, 0, 0),       # nodata
    }

    pipe = (
        Pipeline(name="Land Use Classification", config=cfg)
        .add("Read bands", read_raster, paths=[str(red_path), str(nir_path)])
        .add("Compute NDVI", ndvi, red_idx=0, nir_idx=1)
        .add(
            "Classify",
            threshold_classify,
            breaks=[0.0, 0.2, 0.5],
            labels=[0, 1, 2, 3],
        )
        .add("Write classified", write_colormap_raster, path="classified.tif", colormap=COLORMAP)
    )

    result = pipe.run()

    # Report class distribution
    arr = result.band(0)
    print("\nLand Use Classification Results")
    print("-" * 40)
    for cls, name in CLASS_NAMES.items():
        count = np.sum(arr == cls)
        pct = 100 * count / arr.size
        print(f"  {cls}: {name:<15} {count:>6} pixels ({pct:.1f}%)")

    plot_raster(result, cfg, cmap="YlGn", title="Land Use Classification", save_path="classified.png")
    print(f"\nOutputs: classified.tif, classified.png")


if __name__ == "__main__":
    main()
