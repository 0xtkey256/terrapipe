"""Tests for raster I/O."""

from __future__ import annotations

import numpy as np

from terrapipe.io.readers import RasterDataset, read_raster, read_single_raster
from terrapipe.io.writers import write_raster


class TestRasterDataset:
    def test_2d_input_promoted(self):
        arr = np.ones((10, 10), dtype=np.float32)
        ds = RasterDataset(arr, {})
        assert ds.shape == (1, 10, 10)

    def test_band_access(self, sample_raster):
        b0 = sample_raster.band(0)
        assert b0.shape == (10, 10)

    def test_repr(self, sample_raster):
        r = repr(sample_raster)
        assert "bands=2" in r
        assert "height=10" in r


class TestReadRaster:
    def test_read_single(self, config, sample_tif):
        config.work_dir = sample_tif.parent
        ds = read_single_raster(None, config, path=sample_tif.name)
        assert ds.shape[1] == 10
        assert ds.shape[2] == 10

    def test_read_multi(self, config, two_band_tifs):
        config.work_dir = two_band_tifs[0].parent
        ds = read_raster(
            None,
            config,
            paths=[p.name for p in two_band_tifs],
        )
        assert ds.shape[0] == 2


class TestWriteRaster:
    def test_write_creates_file(self, config, sample_raster):
        write_raster(sample_raster, config, path="output.tif")
        assert (config.work_dir / "output.tif").exists()

    def test_write_no_overwrite(self, config, sample_raster):
        config.overwrite = False
        write_raster(sample_raster, config, path="once.tif")
        import pytest
        with pytest.raises(FileExistsError):
            write_raster(sample_raster, config, path="once.tif")

    def test_roundtrip(self, config, sample_raster):
        write_raster(sample_raster, config, path="roundtrip.tif")
        config.overwrite = True
        loaded = read_single_raster(None, config, path="roundtrip.tif")
        np.testing.assert_allclose(
            loaded.data, sample_raster.data, atol=0.01
        )
