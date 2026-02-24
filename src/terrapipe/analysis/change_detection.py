"""Change detection between multi-temporal rasters."""

from __future__ import annotations

import numpy as np

from terrapipe.core.config import PipelineConfig
from terrapipe.io.readers import RasterDataset


def image_difference(
    data: RasterDataset,
    config: PipelineConfig,
    *,
    before_idx: int = 0,
    after_idx: int = 1,
) -> RasterDataset:
    """Compute per-pixel difference between two bands (after - before).

    Parameters
    ----------
    data : RasterDataset
        Must contain at least two bands representing before/after states.
    config : PipelineConfig
        Pipeline configuration.
    before_idx : int
        Band index for the *before* image.
    after_idx : int
        Band index for the *after* image.

    Returns
    -------
    RasterDataset
        Single-band difference raster.
    """
    before = data.band(before_idx).astype(np.float32)
    after = data.band(after_idx).astype(np.float32)
    diff = after - before
    profile = dict(data.profile)
    profile.update(count=1, dtype="float32", nodata=config.nodata)
    return RasterDataset(diff, profile, band_names=["difference"])


def threshold_change(
    data: RasterDataset,
    config: PipelineConfig,
    *,
    threshold: float,
    band_idx: int = 0,
    absolute: bool = True,
) -> RasterDataset:
    """Binary change mask based on a threshold.

    Pixels whose value (or absolute value) exceeds *threshold* are
    marked as changed (1), all others as unchanged (0).

    Parameters
    ----------
    data : RasterDataset
        Typically a difference raster from :func:`image_difference`.
    config : PipelineConfig
        Pipeline configuration.
    threshold : float
        Change threshold.
    band_idx : int
        Band to threshold.
    absolute : bool
        If True, use the absolute value for comparison.

    Returns
    -------
    RasterDataset
        Single-band binary mask (uint8: 0 = no change, 1 = change).
    """
    arr = data.band(band_idx).astype(np.float32)
    if absolute:
        arr = np.abs(arr)
    mask = (arr > threshold).astype(np.uint8)
    profile = dict(data.profile)
    profile.update(count=1, dtype="uint8", nodata=255)
    return RasterDataset(mask, profile, band_names=["change_mask"])


def dnbr(
    data: RasterDataset,
    config: PipelineConfig,
    *,
    pre_nbr_idx: int = 0,
    post_nbr_idx: int = 1,
) -> RasterDataset:
    """Delta Normalised Burn Ratio for burn severity mapping.

    dNBR = pre-fire NBR - post-fire NBR

    Parameters
    ----------
    data : RasterDataset
        Two-band raster where bands are pre-fire and post-fire NBR.
    config : PipelineConfig
        Pipeline configuration.
    pre_nbr_idx : int
        Band index for pre-fire NBR.
    post_nbr_idx : int
        Band index for post-fire NBR.

    Returns
    -------
    RasterDataset
        Single-band dNBR raster. Higher values indicate greater burn
        severity.
    """
    pre = data.band(pre_nbr_idx).astype(np.float32)
    post = data.band(post_nbr_idx).astype(np.float32)
    result = pre - post
    profile = dict(data.profile)
    profile.update(count=1, dtype="float32", nodata=config.nodata)
    return RasterDataset(result, profile, band_names=["dnbr"])
