#!/usr/bin/env python3
"""Example: Land cover change detection using NDVI differencing.

Compares NDVI from two dates to detect vegetation loss/gain.

Usage
-----
    python 02_change_detection.py --synthetic

Or with real data:
    python 02_change_detection.py \
        --before-red t1_B04.tif --before-nir t1_B08.tif \
        --after-red t2_B04.tif --after-nir t2_B08.tif
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def create_synthetic_pair(out_dir: Path):
    """Create before/after synthetic imagery with vegetation loss."""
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
    veg_before = ((x - 128) ** 2 + (y - 128) ** 2) < 100**2
    # Simulate deforestation in the upper-left quadrant
    deforested = veg_before & (x < 128) & (y < 128)
    veg_after = veg_before & ~deforested

    def make_bands(veg_mask):
        red = np.where(veg_mask, 400, 800).astype(np.float32)
        nir = np.where(veg_mask, 2500, 600).astype(np.float32)
        red += np.random.normal(0, 20, (h, w)).astype(np.float32)
        nir += np.random.normal(0, 50, (h, w)).astype(np.float32)
        return red, nir

    r1, n1 = make_bands(veg_before)
    r2, n2 = make_bands(veg_after)

    paths = {}
    for name, arr in [("t1_red", r1), ("t1_nir", n1), ("t2_red", r2), ("t2_nir", n2)]:
        p = out_dir / f"synthetic_{name}.tif"
        with rasterio.open(p, "w", **profile) as dst:
            dst.write(arr, 1)
        paths[name] = p

    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description="NDVI change detection")
    parser.add_argument("--before-red")
    parser.add_argument("--before-nir")
    parser.add_argument("--after-red")
    parser.add_argument("--after-nir")
    parser.add_argument("--threshold", type=float, default=0.3)
    parser.add_argument("--synthetic", action="store_true")
    args = parser.parse_args()

    from terrapipe import Pipeline, PipelineConfig
    from terrapipe.io.readers import read_raster
    from terrapipe.processing.indices import ndvi
    from terrapipe.analysis.change_detection import image_difference, threshold_change
    from terrapipe.io.writers import write_raster
    from terrapipe.viz.maps import plot_raster

    work_dir = Path(".")
    cfg = PipelineConfig(work_dir=work_dir, overwrite=True)

    if args.synthetic:
        paths = create_synthetic_pair(work_dir)
        before_red, before_nir = paths["t1_red"], paths["t1_nir"]
        after_red, after_nir = paths["t2_red"], paths["t2_nir"]
    else:
        before_red, before_nir = Path(args.before_red), Path(args.before_nir)
        after_red, after_nir = Path(args.after_red), Path(args.after_nir)

    # Step 1: Compute NDVI for both dates
    ndvi_before = (
        Pipeline(name="NDVI T1", config=cfg)
        .add("Read T1", read_raster, paths=[str(before_red), str(before_nir)])
        .add("NDVI", ndvi, red_idx=0, nir_idx=1)
        .run()
    )

    ndvi_after = (
        Pipeline(name="NDVI T2", config=cfg)
        .add("Read T2", read_raster, paths=[str(after_red), str(after_nir)])
        .add("NDVI", ndvi, red_idx=0, nir_idx=1)
        .run()
    )

    # Step 2: Stack and compute difference
    stacked_data = np.concatenate([ndvi_before.data, ndvi_after.data], axis=0)
    from terrapipe.io.readers import RasterDataset

    stacked = RasterDataset(
        stacked_data, ndvi_before.profile, band_names=["ndvi_t1", "ndvi_t2"]
    )

    diff_pipe = (
        Pipeline(name="Change Detection", config=cfg)
        .add("Difference", image_difference, before_idx=0, after_idx=1)
        .add("Write diff", write_raster, path="ndvi_diff.tif")
    )
    diff_result = diff_pipe.run(data=stacked)

    # Step 3: Threshold to binary change mask
    mask_pipe = (
        Pipeline(name="Change Mask", config=cfg)
        .add("Threshold", threshold_change, threshold=args.threshold)
        .add("Write mask", write_raster, path="change_mask.tif", dtype="uint8")
    )
    mask_result = mask_pipe.run(data=diff_result)

    print(f"\nChange detection complete.")
    print(f"  Difference raster: ndvi_diff.tif")
    print(f"  Change mask:       change_mask.tif (threshold={args.threshold})")

    changed = np.sum(mask_result.band(0) == 1)
    total = mask_result.band(0).size
    print(f"  Changed pixels:    {changed}/{total} ({100*changed/total:.1f}%)")

    plot_raster(diff_result, cfg, cmap="RdBu_r", title="NDVI Difference", save_path="ndvi_diff.png")
    print("  Plot saved to ndvi_diff.png")


if __name__ == "__main__":
    main()
