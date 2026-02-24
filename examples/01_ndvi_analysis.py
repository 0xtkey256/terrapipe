#!/usr/bin/env python3
"""Example: Compute NDVI from Sentinel-2 red and NIR bands.

This script demonstrates the basic terrapipe pipeline workflow:
1. Read multi-band raster data
2. Compute a spectral index (NDVI)
3. Visualise the result
4. Write the output

Usage
-----
    python 01_ndvi_analysis.py --red B04.tif --nir B08.tif --output ndvi.tif

To generate synthetic test data for experimentation, run with --synthetic.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def create_synthetic_data(out_dir: Path) -> tuple[Path, Path]:
    """Create synthetic red/NIR rasters for testing."""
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

    # Simulate vegetation pattern
    y, x = np.mgrid[0:h, 0:w]
    veg_mask = ((x - 128) ** 2 + (y - 128) ** 2) < 80**2

    red = np.where(veg_mask, 400 + np.random.normal(0, 20, (h, w)), 800 + np.random.normal(0, 30, (h, w)))
    nir = np.where(veg_mask, 2500 + np.random.normal(0, 100, (h, w)), 600 + np.random.normal(0, 30, (h, w)))

    red_path = out_dir / "synthetic_B04.tif"
    nir_path = out_dir / "synthetic_B08.tif"

    with rasterio.open(red_path, "w", **profile) as dst:
        dst.write(red.astype(np.float32), 1)

    with rasterio.open(nir_path, "w", **profile) as dst:
        dst.write(nir.astype(np.float32), 1)

    print(f"Synthetic data written to {out_dir}")
    return red_path, nir_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute NDVI with terrapipe")
    parser.add_argument("--red", help="Path to red band GeoTIFF")
    parser.add_argument("--nir", help="Path to NIR band GeoTIFF")
    parser.add_argument("--output", "-o", default="ndvi_output.tif")
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Generate and use synthetic test data",
    )
    args = parser.parse_args()

    from terrapipe import Pipeline, PipelineConfig
    from terrapipe.io.readers import read_raster
    from terrapipe.io.writers import write_raster
    from terrapipe.processing.indices import ndvi
    from terrapipe.viz.maps import plot_raster

    work_dir = Path(".")

    if args.synthetic:
        red_path, nir_path = create_synthetic_data(work_dir)
    else:
        if not args.red or not args.nir:
            parser.error("--red and --nir are required unless --synthetic is used")
        red_path, nir_path = Path(args.red), Path(args.nir)

    cfg = PipelineConfig(work_dir=work_dir, overwrite=True)

    pipe = (
        Pipeline(name="NDVI Analysis", config=cfg)
        .add("Read bands", read_raster, paths=[str(red_path), str(nir_path)])
        .add("Compute NDVI", ndvi, red_idx=0, nir_idx=1)
        .add("Write result", write_raster, path=args.output)
    )

    result = pipe.run()
    print(f"\nNDVI output: {args.output}")

    # Quick stats
    from terrapipe.analysis.statistics import raster_stats

    stats = raster_stats(result, cfg)
    print(f"  Min:  {stats['min']:.4f}")
    print(f"  Max:  {stats['max']:.4f}")
    print(f"  Mean: {stats['mean']:.4f}")

    # Plot
    fig = plot_raster(
        result, cfg, cmap="RdYlGn", title="NDVI", save_path="ndvi_plot.png"
    )
    print("  Plot saved to ndvi_plot.png")


if __name__ == "__main__":
    main()
