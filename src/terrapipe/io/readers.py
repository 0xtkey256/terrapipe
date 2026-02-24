"""Raster and vector reading utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.crs import CRS

from terrapipe.core.config import PipelineConfig


class RasterDataset:
    """In-memory representation of a multi-band raster.

    Parameters
    ----------
    data : np.ndarray
        Array of shape ``(bands, height, width)``.
    profile : dict
        Rasterio-compatible profile (transform, crs, dtype, etc.).
    band_names : list[str] | None
        Optional human-readable band names.
    """

    def __init__(
        self,
        data: np.ndarray,
        profile: dict[str, Any],
        band_names: list[str] | None = None,
    ) -> None:
        if data.ndim == 2:
            data = data[np.newaxis, ...]
        self.data = data
        self.profile = dict(profile)
        self.band_names = band_names or [
            f"band_{i}" for i in range(1, data.shape[0] + 1)
        ]

    @property
    def shape(self) -> tuple[int, ...]:
        return self.data.shape

    @property
    def crs(self) -> CRS | None:
        return self.profile.get("crs")

    @property
    def transform(self) -> rasterio.Affine | None:
        return self.profile.get("transform")

    @property
    def bounds(self) -> rasterio.coords.BoundingBox | None:
        t = self.transform
        if t is None:
            return None
        h, w = self.data.shape[1], self.data.shape[2]
        return rasterio.coords.BoundingBox(
            left=t.c, bottom=t.f + t.e * h, right=t.c + t.a * w, top=t.f
        )

    def band(self, index: int) -> np.ndarray:
        """Return a single band by zero-based index."""
        return self.data[index]

    def __repr__(self) -> str:
        b, h, w = self.shape
        return f"RasterDataset(bands={b}, height={h}, width={w}, crs={self.crs})"


def read_raster(
    _data: Any,
    config: PipelineConfig,
    *,
    paths: list[str | Path],
    band_names: list[str] | None = None,
) -> RasterDataset:
    """Read one or more raster files and stack them into a single dataset.

    When multiple paths are provided, each file is read as a single band
    and they are stacked along the band axis. All files must share the
    same spatial extent, resolution, and CRS.

    Parameters
    ----------
    _data : Any
        Ignored (pipeline convention — readers produce initial data).
    config : PipelineConfig
        Pipeline configuration.
    paths : list[str | Path]
        Raster file paths. Resolved relative to ``config.work_dir``.
    band_names : list[str] | None
        Optional labels for each band/file.

    Returns
    -------
    RasterDataset
    """
    resolved = [config.resolve_output(str(p)) for p in paths]
    arrays: list[np.ndarray] = []
    profile: dict[str, Any] = {}

    for path in resolved:
        with rasterio.open(path) as src:
            if not profile:
                profile = dict(src.profile)
            arr = src.read()
            arrays.append(arr)

    stacked = np.concatenate(arrays, axis=0)
    profile.update(count=stacked.shape[0], dtype=str(stacked.dtype))

    names = band_names or [Path(p).stem for p in paths]
    return RasterDataset(stacked, profile, band_names=names)


def read_single_raster(
    _data: Any,
    config: PipelineConfig,
    *,
    path: str | Path,
) -> RasterDataset:
    """Read a single raster file.

    Parameters
    ----------
    _data : Any
        Ignored.
    config : PipelineConfig
        Pipeline configuration.
    path : str | Path
        Raster file path.

    Returns
    -------
    RasterDataset
    """
    resolved = config.resolve_output(str(path))
    with rasterio.open(resolved) as src:
        data = src.read()
        profile = dict(src.profile)
    return RasterDataset(data, profile)


def read_vector(
    _data: Any,
    _config: PipelineConfig,
    *,
    path: str | Path,
) -> gpd.GeoDataFrame:
    """Read a vector file (GeoJSON, Shapefile, GeoPackage, etc.).

    Parameters
    ----------
    _data : Any
        Ignored.
    _config : PipelineConfig
        Pipeline configuration.
    path : str | Path
        Vector file path.

    Returns
    -------
    GeoDataFrame
    """
    return gpd.read_file(path)
