"""Spectral vegetation and water indices."""

from __future__ import annotations

import numpy as np

from terrapipe.core.config import PipelineConfig
from terrapipe.io.readers import RasterDataset


def _safe_ratio(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Compute a / b, returning 0 where b == 0."""
    with np.errstate(divide="ignore", invalid="ignore"):
        result = np.where(b != 0, a / b, 0.0)
    return result.astype(np.float32)


def _normalised_diff(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Compute (a - b) / (a + b), handling division by zero."""
    with np.errstate(divide="ignore", invalid="ignore"):
        denom = a + b
        result = np.where(denom != 0, (a - b) / denom, 0.0)
    return result.astype(np.float32)


def ndvi(
    data: RasterDataset,
    config: PipelineConfig,
    *,
    red_idx: int = 0,
    nir_idx: int = 1,
) -> RasterDataset:
    """Normalised Difference Vegetation Index.

    NDVI = (NIR - Red) / (NIR + Red)

    Parameters
    ----------
    data : RasterDataset
        Must contain at least red and NIR bands.
    config : PipelineConfig
        Pipeline configuration.
    red_idx : int
        Zero-based band index for the red band.
    nir_idx : int
        Zero-based band index for the NIR band.

    Returns
    -------
    RasterDataset
        Single-band NDVI raster with values in [-1, 1].
    """
    red = data.band(red_idx).astype(np.float32)
    nir = data.band(nir_idx).astype(np.float32)
    result = _normalised_diff(nir, red)
    profile = dict(data.profile)
    profile.update(count=1, dtype="float32", nodata=config.nodata)
    return RasterDataset(result, profile, band_names=["ndvi"])


def ndwi(
    data: RasterDataset,
    config: PipelineConfig,
    *,
    green_idx: int = 0,
    nir_idx: int = 1,
) -> RasterDataset:
    """Normalised Difference Water Index (McFeeters, 1996).

    NDWI = (Green - NIR) / (Green + NIR)

    Parameters
    ----------
    data : RasterDataset
        Must contain green and NIR bands.
    config : PipelineConfig
        Pipeline configuration.
    green_idx : int
        Zero-based band index for the green band.
    nir_idx : int
        Zero-based band index for the NIR band.

    Returns
    -------
    RasterDataset
        Single-band NDWI raster.
    """
    green = data.band(green_idx).astype(np.float32)
    nir = data.band(nir_idx).astype(np.float32)
    result = _normalised_diff(green, nir)
    profile = dict(data.profile)
    profile.update(count=1, dtype="float32", nodata=config.nodata)
    return RasterDataset(result, profile, band_names=["ndwi"])


def savi(
    data: RasterDataset,
    config: PipelineConfig,
    *,
    red_idx: int = 0,
    nir_idx: int = 1,
    soil_factor: float = 0.5,
) -> RasterDataset:
    """Soil Adjusted Vegetation Index (Huete, 1988).

    SAVI = ((NIR - Red) / (NIR + Red + L)) * (1 + L)

    Parameters
    ----------
    data : RasterDataset
        Must contain red and NIR bands.
    config : PipelineConfig
        Pipeline configuration.
    red_idx : int
        Zero-based band index for the red band.
    nir_idx : int
        Zero-based band index for the NIR band.
    soil_factor : float
        Soil brightness correction factor *L* (default 0.5).

    Returns
    -------
    RasterDataset
        Single-band SAVI raster.
    """
    red = data.band(red_idx).astype(np.float32)
    nir = data.band(nir_idx).astype(np.float32)
    sf = soil_factor
    with np.errstate(divide="ignore", invalid="ignore"):
        denom = nir + red + sf
        result = np.where(denom != 0, ((nir - red) / denom) * (1 + sf), 0.0)
    result = result.astype(np.float32)
    profile = dict(data.profile)
    profile.update(count=1, dtype="float32", nodata=config.nodata)
    return RasterDataset(result, profile, band_names=["savi"])


def evi(
    data: RasterDataset,
    config: PipelineConfig,
    *,
    blue_idx: int = 0,
    red_idx: int = 1,
    nir_idx: int = 2,
    gain: float = 2.5,
    c1: float = 6.0,
    c2: float = 7.5,
    soil_factor: float = 1.0,
) -> RasterDataset:
    """Enhanced Vegetation Index.

    EVI = G * ((NIR - Red) / (NIR + C1*Red - C2*Blue + L))

    Parameters
    ----------
    data : RasterDataset
        Must contain blue, red, and NIR bands.
    config : PipelineConfig
        Pipeline configuration.
    blue_idx, red_idx, nir_idx : int
        Zero-based band indices.
    gain : float
        Gain factor *G* (default 2.5).
    c1, c2 : float
        Atmospheric resistance coefficients.
    soil_factor : float
        Canopy background adjustment *L*.

    Returns
    -------
    RasterDataset
        Single-band EVI raster.
    """
    blue = data.band(blue_idx).astype(np.float32)
    red = data.band(red_idx).astype(np.float32)
    nir = data.band(nir_idx).astype(np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        denom = nir + c1 * red - c2 * blue + soil_factor
        result = np.where(denom != 0, gain * (nir - red) / denom, 0.0)
    result = result.astype(np.float32)
    profile = dict(data.profile)
    profile.update(count=1, dtype="float32", nodata=config.nodata)
    return RasterDataset(result, profile, band_names=["evi"])


def nbr(
    data: RasterDataset,
    config: PipelineConfig,
    *,
    nir_idx: int = 0,
    swir_idx: int = 1,
) -> RasterDataset:
    """Normalised Burn Ratio.

    NBR = (NIR - SWIR) / (NIR + SWIR)

    Parameters
    ----------
    data : RasterDataset
        Must contain NIR and SWIR bands.
    config : PipelineConfig
        Pipeline configuration.
    nir_idx : int
        Zero-based band index for NIR.
    swir_idx : int
        Zero-based band index for SWIR.

    Returns
    -------
    RasterDataset
        Single-band NBR raster.
    """
    nir = data.band(nir_idx).astype(np.float32)
    swir = data.band(swir_idx).astype(np.float32)
    result = _normalised_diff(nir, swir)
    profile = dict(data.profile)
    profile.update(count=1, dtype="float32", nodata=config.nodata)
    return RasterDataset(result, profile, band_names=["nbr"])
