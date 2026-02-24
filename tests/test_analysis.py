"""Tests for analysis modules."""

from __future__ import annotations

import numpy as np

from terrapipe.analysis.change_detection import (
    image_difference,
    threshold_change,
)
from terrapipe.analysis.classification import threshold_classify
from terrapipe.analysis.statistics import histogram, raster_stats
from terrapipe.processing.indices import ndvi


class TestChangeDetection:
    def test_image_difference(self, sample_raster, config):
        result = image_difference(
            sample_raster, config, before_idx=0, after_idx=1
        )
        assert result.shape == (1, 10, 10)
        diff = result.band(0)
        expected = sample_raster.band(1) - sample_raster.band(0)
        np.testing.assert_allclose(diff, expected)

    def test_threshold_change(self, sample_raster, config):
        diff = image_difference(
            sample_raster, config, before_idx=0, after_idx=1
        )
        mask = threshold_change(diff, config, threshold=50.0)
        assert mask.shape == (1, 10, 10)
        arr = mask.band(0)
        assert set(np.unique(arr)).issubset({0, 1})


class TestClassification:
    def test_threshold_classify(self, sample_raster, config):
        ndvi_ds = ndvi(sample_raster, config)
        classified = threshold_classify(
            ndvi_ds, config, breaks=[-0.1, 0.2, 0.5]
        )
        assert classified.shape == (1, 10, 10)
        arr = classified.band(0)
        assert arr.dtype == np.uint8
        assert np.all(arr <= 3)

    def test_threshold_classify_custom_labels(self, sample_raster, config):
        ndvi_ds = ndvi(sample_raster, config)
        classified = threshold_classify(
            ndvi_ds, config, breaks=[0.3], labels=[10, 20]
        )
        arr = classified.band(0)
        assert set(np.unique(arr)).issubset({10, 20})


class TestStatistics:
    def test_raster_stats(self, sample_raster, config):
        stats = raster_stats(sample_raster, config, band_idx=0)
        assert "min" in stats
        assert "max" in stats
        assert "mean" in stats
        assert stats["valid_pixels"] > 0

    def test_histogram(self, sample_raster, config):
        counts, edges = histogram(sample_raster, config, band_idx=0, bins=10)
        assert len(counts) == 10
        assert len(edges) == 11
