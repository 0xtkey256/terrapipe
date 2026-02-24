"""Raster and vector writing utilities."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import rasterio

from terrapipe.core.config import PipelineConfig
from terrapipe.io.readers import RasterDataset


def write_raster(
    data: RasterDataset,
    config: PipelineConfig,
    *,
    path: str | Path,
    dtype: str | None = None,
) -> RasterDataset:
    """Write a RasterDataset to a GeoTIFF file.

    Parameters
    ----------
    data : RasterDataset
        The raster to write.
    config : PipelineConfig
        Pipeline configuration.
    path : str | Path
        Output file path, resolved relative to ``config.work_dir``.
    dtype : str | None
        Override output dtype. Defaults to ``config.dtype``.

    Returns
    -------
    RasterDataset
        The input data, passed through unchanged.
    """
    out_path = config.resolve_output(str(path))

    if out_path.exists() and not config.overwrite:
        raise FileExistsError(
            f"{out_path} already exists. Set config.overwrite=True to overwrite."
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_dtype = dtype or config.dtype

    profile = dict(data.profile)
    profile.update(
        driver="GTiff",
        dtype=out_dtype,
        count=data.shape[0],
        height=data.shape[1],
        width=data.shape[2],
        compress="lzw",
    )

    arr = data.data.astype(np.dtype(out_dtype))

    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(arr)

    return data


def write_colormap_raster(
    data: RasterDataset,
    config: PipelineConfig,
    *,
    path: str | Path,
    colormap: dict[int, tuple[int, int, int, int]],
) -> RasterDataset:
    """Write a single-band classified raster with a colormap.

    Parameters
    ----------
    data : RasterDataset
        Single-band classification raster.
    config : PipelineConfig
        Pipeline configuration.
    path : str | Path
        Output file path.
    colormap : dict[int, tuple[int, int, int, int]]
        Mapping of pixel values to RGBA colors.

    Returns
    -------
    RasterDataset
        The input data, passed through unchanged.
    """
    out_path = config.resolve_output(str(path))
    out_path.parent.mkdir(parents=True, exist_ok=True)

    profile = dict(data.profile)
    profile.update(
        driver="GTiff",
        dtype="uint8",
        count=1,
        height=data.shape[1],
        width=data.shape[2],
    )

    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(data.data[0:1].astype(np.uint8))
        dst.write_colormap(1, colormap)

    return data
