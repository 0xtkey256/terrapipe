"""Pipeline engine for chaining geospatial operations."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from terrapipe.core.config import PipelineConfig


@dataclass
class Step:
    """A single processing step in a pipeline.

    Parameters
    ----------
    name : str
        Human-readable name for the step.
    fn : Callable
        The function to execute. Receives ``(data, config, **params)``
        and must return the transformed data.
    params : dict
        Keyword arguments forwarded to *fn*.
    """

    name: str
    fn: Callable[..., Any]
    params: dict[str, Any] = field(default_factory=dict)


class Pipeline:
    """A chainable sequence of geospatial processing steps.

    Example
    -------
    >>> from terrapipe import Pipeline
    >>> from terrapipe.io.readers import read_raster
    >>> from terrapipe.processing.indices import ndvi
    >>>
    >>> pipe = Pipeline(name="NDVI workflow")
    >>> pipe.add("Read bands", read_raster, paths=["B04.tif", "B08.tif"])
    >>> pipe.add("Compute NDVI", ndvi, red_idx=0, nir_idx=1)
    >>> result = pipe.run()
    """

    def __init__(
        self,
        name: str = "pipeline",
        config: PipelineConfig | None = None,
    ) -> None:
        self.name = name
        self.config = config or PipelineConfig()
        self._steps: list[Step] = []
        self._log: list[dict[str, Any]] = []

    def add(self, name: str, fn: Callable[..., Any], **params: Any) -> Pipeline:
        """Append a processing step.

        Parameters
        ----------
        name : str
            Human-readable label shown during execution.
        fn : Callable
            Function with signature ``(data, config, **params) -> data``.
        **params
            Extra keyword arguments forwarded to *fn*.

        Returns
        -------
        Pipeline
            Self, for method chaining.
        """
        self._steps.append(Step(name=name, fn=fn, params=params))
        return self

    def run(self, data: Any = None) -> Any:
        """Execute all steps sequentially.

        Parameters
        ----------
        data : Any, optional
            Initial input data. If *None*, the first step is expected to
            produce the initial dataset (e.g. a reader step).

        Returns
        -------
        Any
            Output of the final step.
        """
        self._log.clear()
        if self.config.verbose:
            print(f"=== {self.name} ({len(self._steps)} steps) ===")

        for i, step in enumerate(self._steps, 1):
            if self.config.verbose:
                print(f"  [{i}/{len(self._steps)}] {step.name} ... ", end="")

            t0 = time.perf_counter()
            data = step.fn(data, self.config, **step.params)
            elapsed = time.perf_counter() - t0

            self._log.append(
                {"step": step.name, "elapsed_s": round(elapsed, 3)}
            )
            if self.config.verbose:
                print(f"done ({elapsed:.2f}s)")

        if self.config.verbose:
            total = sum(e["elapsed_s"] for e in self._log)
            print(f"=== Completed in {total:.2f}s ===")

        return data

    @property
    def log(self) -> list[dict[str, Any]]:
        """Execution log from the last :meth:`run` call."""
        return list(self._log)

    def __repr__(self) -> str:
        step_names = ", ".join(s.name for s in self._steps)
        return f"Pipeline(name={self.name!r}, steps=[{step_names}])"

    def __len__(self) -> int:
        return len(self._steps)
