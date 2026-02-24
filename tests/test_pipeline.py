"""Tests for the core pipeline engine."""

from __future__ import annotations

from terrapipe.core.config import PipelineConfig
from terrapipe.core.pipeline import Pipeline


def _add_one(data, config, **kwargs):
    return data + 1


def _multiply(data, config, *, factor=2):
    return data * factor


class TestPipeline:
    def test_empty_pipeline(self, config):
        pipe = Pipeline(name="empty", config=config)
        assert len(pipe) == 0
        result = pipe.run(data=42)
        assert result == 42

    def test_single_step(self, config):
        pipe = Pipeline(name="single", config=config)
        pipe.add("Add one", _add_one)
        result = pipe.run(data=0)
        assert result == 1

    def test_chained_steps(self, config):
        pipe = (
            Pipeline(name="chain", config=config)
            .add("Add one", _add_one)
            .add("Multiply by 3", _multiply, factor=3)
        )
        result = pipe.run(data=5)
        assert result == 18  # (5 + 1) * 3

    def test_log_populated(self, config):
        pipe = (
            Pipeline(name="log", config=config)
            .add("Step A", _add_one)
            .add("Step B", _add_one)
        )
        pipe.run(data=0)
        log = pipe.log
        assert len(log) == 2
        assert log[0]["step"] == "Step A"
        assert log[1]["step"] == "Step B"
        assert all("elapsed_s" in entry for entry in log)

    def test_repr(self, config):
        pipe = Pipeline(name="test", config=config)
        pipe.add("A", _add_one)
        pipe.add("B", _multiply)
        assert "test" in repr(pipe)
        assert "A" in repr(pipe)


class TestPipelineConfig:
    def test_defaults(self):
        cfg = PipelineConfig()
        assert cfg.crs == "EPSG:4326"
        assert cfg.nodata == -9999.0
        assert cfg.verbose is True

    def test_resolve_output_relative(self, tmp_path):
        cfg = PipelineConfig(work_dir=tmp_path)
        out = cfg.resolve_output("result.tif")
        assert out == tmp_path / "result.tif"

    def test_resolve_output_absolute(self, tmp_path):
        cfg = PipelineConfig(work_dir=tmp_path)
        absolute = "/tmp/absolute.tif"
        out = cfg.resolve_output(absolute)
        assert str(out) == absolute
