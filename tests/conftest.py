"""Shared test fixtures."""

from __future__ import annotations

import numpy as np
import pytest
import rasterio
from rasterio.crs import CRS
from rasterio.transform import from_bounds

from terrapipe.core.config import PipelineConfig
from terrapipe.io.readers import RasterDataset


@pytest.fixture
def config(tmp_path):
    """Default pipeline config pointing at a temp directory."""
    return PipelineConfig(work_dir=tmp_path, overwrite=True)


@pytest.fixture
def sample_raster():
    """A 2-band 10x10 raster with known values.

    Band 0 (red): values 100–200
    Band 1 (nir): values 200–300
    """
    np.random.seed(42)
    red = np.random.randint(100, 200, (10, 10)).astype(np.float32)
    nir = np.random.randint(200, 300, (10, 10)).astype(np.float32)
    data = np.stack([red, nir], axis=0)
    profile = {
        "driver": "GTiff",
        "dtype": "float32",
        "width": 10,
        "height": 10,
        "count": 2,
        "crs": CRS.from_epsg(4326),
        "transform": from_bounds(0, 0, 1, 1, 10, 10),
        "nodata": -9999.0,
    }
    return RasterDataset(data, profile, band_names=["red", "nir"])


@pytest.fixture
def sample_3band_raster():
    """A 3-band 10x10 raster (blue, red, nir)."""
    np.random.seed(42)
    blue = np.random.randint(50, 150, (10, 10)).astype(np.float32)
    red = np.random.randint(100, 200, (10, 10)).astype(np.float32)
    nir = np.random.randint(200, 300, (10, 10)).astype(np.float32)
    data = np.stack([blue, red, nir], axis=0)
    profile = {
        "driver": "GTiff",
        "dtype": "float32",
        "width": 10,
        "height": 10,
        "count": 3,
        "crs": CRS.from_epsg(4326),
        "transform": from_bounds(0, 0, 1, 1, 10, 10),
        "nodata": -9999.0,
    }
    return RasterDataset(data, profile, band_names=["blue", "red", "nir"])


@pytest.fixture
def sample_tif(tmp_path, sample_raster):
    """Write sample_raster to a GeoTIFF and return its path."""
    path = tmp_path / "sample.tif"
    profile = dict(sample_raster.profile)
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(sample_raster.data)
    return path


@pytest.fixture
def two_band_tifs(tmp_path, sample_raster):
    """Write each band of sample_raster to separate TIFs."""
    paths = []
    for i, name in enumerate(sample_raster.band_names):
        path = tmp_path / f"{name}.tif"
        profile = dict(sample_raster.profile)
        profile.update(count=1)
        with rasterio.open(path, "w", **profile) as dst:
            dst.write(sample_raster.data[i : i + 1])
        paths.append(path)
    return paths
