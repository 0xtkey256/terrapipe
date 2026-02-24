"""Raster clipping operations."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import rasterio.mask
import rasterio.transform
from shapely.geometry import mapping

from terrapipe.core.config import PipelineConfig
from terrapipe.io.readers import RasterDataset


def clip_to_geometry(
    data: RasterDataset,
    config: PipelineConfig,
    *,
    geometry_path: str | Path | None = None,
    geometry: Any | None = None,
    crop: bool = True,
    all_touched: bool = False,
) -> RasterDataset:
    """Clip a raster to a vector geometry.

    Supply either *geometry_path* (path to GeoJSON / Shapefile / etc.)
    or *geometry* (a Shapely geometry object or GeoJSON-like dict).

    Parameters
    ----------
    data : RasterDataset
        Input raster dataset.
    config : PipelineConfig
        Pipeline configuration.
    geometry_path : str | Path | None
        Path to a vector file whose union geometry is used for clipping.
    geometry : Any | None
        A Shapely geometry or GeoJSON-like dict.
    crop : bool
        Whether to crop the output to the geometry extent.
    all_touched : bool
        If True, include all pixels touched by the geometry.

    Returns
    -------
    RasterDataset
        Clipped raster.
    """
    if geometry_path is not None:
        gdf = gpd.read_file(geometry_path)
        if data.crs and gdf.crs and gdf.crs != data.crs:
            gdf = gdf.to_crs(data.crs)
        shapes = [mapping(geom) for geom in gdf.geometry]
    elif geometry is not None:
        shapes = [mapping(geometry) if hasattr(geometry, "geom_type") else geometry]
    else:
        raise ValueError("Provide either geometry_path or geometry.")

    out_image, out_transform = rasterio.mask.mask(
        _memory_dataset(data),
        shapes,
        crop=crop,
        all_touched=all_touched,
        nodata=config.nodata,
    )

    profile = dict(data.profile)
    profile.update(
        transform=out_transform,
        height=out_image.shape[1],
        width=out_image.shape[2],
        nodata=config.nodata,
    )
    return RasterDataset(out_image, profile, band_names=data.band_names)


def clip_to_bounds(
    data: RasterDataset,
    config: PipelineConfig,
    *,
    bounds: tuple[float, float, float, float],
) -> RasterDataset:
    """Clip a raster to a bounding box (left, bottom, right, top).

    Parameters
    ----------
    data : RasterDataset
        Input raster dataset.
    config : PipelineConfig
        Pipeline configuration.
    bounds : tuple[float, float, float, float]
        Bounding box as (west, south, east, north).

    Returns
    -------
    RasterDataset
        Clipped raster.
    """
    from shapely.geometry import box

    return clip_to_geometry(data, config, geometry=box(*bounds), crop=True)


class _MemDataset:
    """Minimal rasterio-compatible in-memory dataset for mask operations."""

    def __init__(self, ds: RasterDataset) -> None:
        self._ds = ds

    @property
    def nodata(self) -> float | None:
        return self._ds.profile.get("nodata")

    @property
    def transform(self) -> Any:
        return self._ds.transform

    @property
    def crs(self) -> Any:
        return self._ds.crs

    @property
    def shape(self) -> tuple[int, int]:
        return self._ds.data.shape[1], self._ds.data.shape[2]

    @property
    def count(self) -> int:
        return self._ds.data.shape[0]

    def read(
        self,
        indexes: Any = None,
        window: Any = None,
        out_shape: Any = None,
        **kwargs: Any,
    ) -> np.ndarray:
        return self._ds.data


def _memory_dataset(ds: RasterDataset) -> _MemDataset:
    return _MemDataset(ds)
