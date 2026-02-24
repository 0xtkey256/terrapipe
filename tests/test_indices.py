"""Tests for spectral index computations."""

from __future__ import annotations

import numpy as np

from terrapipe.processing.indices import evi, nbr, ndvi, ndwi, savi


class TestNDVI:
    def test_output_shape(self, sample_raster, config):
        result = ndvi(sample_raster, config, red_idx=0, nir_idx=1)
        assert result.shape == (1, 10, 10)
        assert result.band_names == ["ndvi"]

    def test_values_in_range(self, sample_raster, config):
        result = ndvi(sample_raster, config, red_idx=0, nir_idx=1)
        arr = result.band(0)
        valid = arr[arr != config.nodata]
        assert np.all(valid >= -1.0)
        assert np.all(valid <= 1.0)

    def test_known_values(self, config):
        """When NIR > Red, NDVI should be positive."""
        from rasterio.crs import CRS
        from rasterio.transform import from_bounds

        from terrapipe.io.readers import RasterDataset

        red = np.full((5, 5), 100.0, dtype=np.float32)
        nir = np.full((5, 5), 300.0, dtype=np.float32)
        data = np.stack([red, nir])
        profile = {
            "crs": CRS.from_epsg(4326),
            "transform": from_bounds(0, 0, 1, 1, 5, 5),
            "nodata": -9999.0,
        }
        ds = RasterDataset(data, profile)
        result = ndvi(ds, config)
        expected = (300 - 100) / (300 + 100)  # 0.5
        np.testing.assert_allclose(result.band(0), expected, atol=1e-6)

    def test_division_by_zero(self, config):
        """Where both bands are zero, NDVI should be 0 (not NaN)."""
        from rasterio.crs import CRS
        from rasterio.transform import from_bounds

        from terrapipe.io.readers import RasterDataset

        data = np.zeros((2, 3, 3), dtype=np.float32)
        profile = {
            "crs": CRS.from_epsg(4326),
            "transform": from_bounds(0, 0, 1, 1, 3, 3),
        }
        ds = RasterDataset(data, profile)
        result = ndvi(ds, config)
        assert not np.any(np.isnan(result.band(0)))


class TestNDWI:
    def test_output_shape(self, sample_raster, config):
        result = ndwi(sample_raster, config, green_idx=0, nir_idx=1)
        assert result.shape == (1, 10, 10)
        assert result.band_names == ["ndwi"]


class TestSAVI:
    def test_output_shape(self, sample_raster, config):
        result = savi(sample_raster, config, red_idx=0, nir_idx=1)
        assert result.shape == (1, 10, 10)
        assert result.band_names == ["savi"]


class TestEVI:
    def test_output_shape(self, sample_3band_raster, config):
        result = evi(
            sample_3band_raster, config, blue_idx=0, red_idx=1, nir_idx=2
        )
        assert result.shape == (1, 10, 10)
        assert result.band_names == ["evi"]


class TestNBR:
    def test_output_shape(self, sample_raster, config):
        result = nbr(sample_raster, config, nir_idx=0, swir_idx=1)
        assert result.shape == (1, 10, 10)
        assert result.band_names == ["nbr"]
