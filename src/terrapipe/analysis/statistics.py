"""Zonal and raster-wide statistics."""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import numpy as np
from rasterio.features import geometry_mask
from shapely.geometry import mapping

from terrapipe.core.config import PipelineConfig
from terrapipe.io.readers import RasterDataset


def raster_stats(
    data: RasterDataset,
    config: PipelineConfig,
    *,
    band_idx: int = 0,
) -> dict[str, float]:
    """Compute basic statistics for a raster band.

    Parameters
    ----------
    data : RasterDataset
        Input raster.
    config : PipelineConfig
        Pipeline configuration.
    band_idx : int
        Band to analyse.

    Returns
    -------
    dict[str, float]
        Dictionary with min, max, mean, std, median, and valid_pixels.
    """
    arr = data.band(band_idx).astype(np.float64)
    nodata = data.profile.get("nodata", config.nodata)
    valid = arr[arr != nodata] if nodata is not None else arr.ravel()

    if valid.size == 0:
        return {
            "min": float("nan"),
            "max": float("nan"),
            "mean": float("nan"),
            "std": float("nan"),
            "median": float("nan"),
            "valid_pixels": 0,
        }

    return {
        "min": float(np.nanmin(valid)),
        "max": float(np.nanmax(valid)),
        "mean": float(np.nanmean(valid)),
        "std": float(np.nanstd(valid)),
        "median": float(np.nanmedian(valid)),
        "valid_pixels": int(valid.size),
    }


def zonal_stats(
    data: RasterDataset,
    config: PipelineConfig,
    *,
    zones_path: str | Path,
    band_idx: int = 0,
    stats: list[str] | None = None,
) -> gpd.GeoDataFrame:
    """Compute zonal statistics for each polygon in a vector file.

    Parameters
    ----------
    data : RasterDataset
        Input raster.
    config : PipelineConfig
        Pipeline configuration.
    zones_path : str | Path
        Path to a vector file (GeoJSON, Shapefile, etc.) with zone
        polygons.
    band_idx : int
        Band to analyse.
    stats : list[str] | None
        Statistics to compute. Defaults to ``["min", "max", "mean",
        "std", "count"]``.

    Returns
    -------
    GeoDataFrame
        The input zones with new columns for each requested statistic.
    """
    requested = stats or ["min", "max", "mean", "std", "count"]
    gdf = gpd.read_file(zones_path)

    if data.crs and gdf.crs and gdf.crs != data.crs:
        gdf = gdf.to_crs(data.crs)

    arr = data.band(band_idx).astype(np.float64)
    nodata = data.profile.get("nodata", config.nodata)
    transform = data.transform
    h, w = arr.shape

    results: dict[str, list[float]] = {s: [] for s in requested}

    for geom in gdf.geometry:
        mask = geometry_mask(
            [mapping(geom)],
            out_shape=(h, w),
            transform=transform,
            invert=True,
        )
        masked = arr[mask]
        if nodata is not None:
            masked = masked[masked != nodata]

        row: dict[str, float] = {}
        if masked.size == 0:
            row = {s: float("nan") for s in requested}
        else:
            _stat_funcs = {
                "min": lambda a: float(np.nanmin(a)),
                "max": lambda a: float(np.nanmax(a)),
                "mean": lambda a: float(np.nanmean(a)),
                "std": lambda a: float(np.nanstd(a)),
                "median": lambda a: float(np.nanmedian(a)),
                "sum": lambda a: float(np.nansum(a)),
                "count": lambda a: float(a.size),
            }
            for s in requested:
                fn = _stat_funcs.get(s)
                row[s] = fn(masked) if fn else float("nan")

        for s in requested:
            results[s].append(row[s])

    for s in requested:
        gdf[s] = results[s]

    return gdf


def histogram(
    data: RasterDataset,
    config: PipelineConfig,
    *,
    band_idx: int = 0,
    bins: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute a histogram for a raster band.

    Parameters
    ----------
    data : RasterDataset
        Input raster.
    config : PipelineConfig
        Pipeline configuration.
    band_idx : int
        Band to analyse.
    bins : int
        Number of histogram bins.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Counts and bin edges.
    """
    arr = data.band(band_idx).astype(np.float64)
    nodata = data.profile.get("nodata", config.nodata)
    if nodata is not None:
        arr = arr[arr != nodata]
    return np.histogram(arr, bins=bins)
