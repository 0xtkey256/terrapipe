"""Pipeline configuration."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class PipelineConfig:
    """Configuration for a processing pipeline.

    Parameters
    ----------
    work_dir : Path
        Working directory for intermediate outputs.
    crs : str
        Default coordinate reference system (EPSG code).
    nodata : float
        Default nodata value for raster operations.
    dtype : str
        Default output data type for rasters.
    overwrite : bool
        Whether to overwrite existing output files.
    verbose : bool
        Whether to print progress messages.
    """

    work_dir: Path = field(default_factory=lambda: Path("."))
    crs: str = "EPSG:4326"
    nodata: float = -9999.0
    dtype: str = "float32"
    overwrite: bool = False
    verbose: bool = True

    def __post_init__(self) -> None:
        self.work_dir = Path(self.work_dir)

    def resolve_output(self, name: str) -> Path:
        """Resolve an output path relative to the working directory."""
        path = Path(name)
        if path.is_absolute():
            return path
        return self.work_dir / path
