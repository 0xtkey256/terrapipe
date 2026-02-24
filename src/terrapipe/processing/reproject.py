"""Raster reprojection and resampling."""

from __future__ import annotations

import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.transform import from_bounds
from rasterio.warp import calculate_default_transform, reproject

from terrapipe.core.config import PipelineConfig
from terrapipe.io.readers import RasterDataset

_RESAMPLING_MAP = {
    "nearest": Resampling.nearest,
    "bilinear": Resampling.bilinear,
    "cubic": Resampling.cubic,
    "cubic_spline": Resampling.cubic_spline,
    "lanczos": Resampling.lanczos,
    "average": Resampling.average,
    "mode": Resampling.mode,
}


def reproject_raster(
    data: RasterDataset,
    config: PipelineConfig,
    *,
    dst_crs: str | None = None,
    resolution: float | tuple[float, float] | None = None,
    resampling: str = "bilinear",
) -> RasterDataset:
    """Reproject a raster to a new CRS and/or resolution.

    Parameters
    ----------
    data : RasterDataset
        Input raster.
    config : PipelineConfig
        Pipeline configuration.  ``config.crs`` is used when *dst_crs*
        is not specified.
    dst_crs : str | None
        Target CRS string (e.g. ``"EPSG:32633"``).  Falls back to
        ``config.crs``.
    resolution : float | tuple[float, float] | None
        Target pixel size.  A single value produces square pixels.
    resampling : str
        Resampling method name (see ``_RESAMPLING_MAP``).

    Returns
    -------
    RasterDataset
        Reprojected raster.
    """
    target_crs = CRS.from_user_input(dst_crs or config.crs)
    resamp = _RESAMPLING_MAP.get(resampling, Resampling.bilinear)

    src_crs = data.crs
    src_transform = data.transform
    bands, src_h, src_w = data.shape

    if resolution is not None:
        if isinstance(resolution, (int, float)):
            res = (resolution, resolution)
        else:
            res = resolution
    else:
        res = None

    dst_transform, dst_w, dst_h = calculate_default_transform(
        src_crs,
        target_crs,
        src_w,
        src_h,
        *rasterio.transform.array_bounds(src_h, src_w, src_transform),
        resolution=res,
    )

    dst_data = np.zeros((bands, dst_h, dst_w), dtype=np.float32)

    for i in range(bands):
        reproject(
            source=data.data[i],
            destination=dst_data[i],
            src_transform=src_transform,
            src_crs=src_crs,
            dst_transform=dst_transform,
            dst_crs=target_crs,
            resampling=resamp,
            src_nodata=data.profile.get("nodata"),
            dst_nodata=config.nodata,
        )

    profile = dict(data.profile)
    profile.update(
        crs=target_crs,
        transform=dst_transform,
        width=dst_w,
        height=dst_h,
        dtype="float32",
        nodata=config.nodata,
    )
    return RasterDataset(dst_data, profile, band_names=data.band_names)


def resample_raster(
    data: RasterDataset,
    config: PipelineConfig,
    *,
    scale_factor: float = 1.0,
    resampling: str = "bilinear",
) -> RasterDataset:
    """Resample a raster by a scale factor (same CRS).

    Parameters
    ----------
    data : RasterDataset
        Input raster.
    config : PipelineConfig
        Pipeline configuration.
    scale_factor : float
        Values > 1 upsample (more pixels), < 1 downsample.
    resampling : str
        Resampling method name.

    Returns
    -------
    RasterDataset
        Resampled raster.
    """
    bands, src_h, src_w = data.shape
    dst_h = int(src_h * scale_factor)
    dst_w = int(src_w * scale_factor)
    resamp = _RESAMPLING_MAP.get(resampling, Resampling.bilinear)

    bounds = data.bounds
    dst_transform = from_bounds(
        bounds.left, bounds.bottom, bounds.right, bounds.top, dst_w, dst_h
    )

    dst_data = np.zeros((bands, dst_h, dst_w), dtype=np.float32)
    for i in range(bands):
        reproject(
            source=data.data[i],
            destination=dst_data[i],
            src_transform=data.transform,
            src_crs=data.crs,
            dst_transform=dst_transform,
            dst_crs=data.crs,
            resampling=resamp,
            src_nodata=data.profile.get("nodata"),
            dst_nodata=config.nodata,
        )

    profile = dict(data.profile)
    profile.update(
        transform=dst_transform,
        width=dst_w,
        height=dst_h,
        dtype="float32",
        nodata=config.nodata,
    )
    return RasterDataset(dst_data, profile, band_names=data.band_names)
