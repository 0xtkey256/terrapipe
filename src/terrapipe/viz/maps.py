"""Raster and vector visualization helpers."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from terrapipe.core.config import PipelineConfig
from terrapipe.io.readers import RasterDataset


def plot_raster(
    data: RasterDataset,
    config: PipelineConfig,
    *,
    band_idx: int = 0,
    cmap: str = "viridis",
    title: str | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    figsize: tuple[int, int] = (10, 8),
    save_path: str | Path | None = None,
) -> Figure:
    """Plot a single raster band.

    Parameters
    ----------
    data : RasterDataset
        Raster to visualise.
    config : PipelineConfig
        Pipeline configuration.
    band_idx : int
        Band index to plot.
    cmap : str
        Matplotlib colormap name.
    title : str | None
        Plot title.
    vmin, vmax : float | None
        Colour scale range.
    figsize : tuple[int, int]
        Figure size in inches.
    save_path : str | Path | None
        If provided, save the figure to this path.

    Returns
    -------
    matplotlib.figure.Figure
    """
    arr = data.band(band_idx).astype(np.float32)
    nodata = data.profile.get("nodata", config.nodata)
    if nodata is not None:
        arr = np.ma.masked_equal(arr, nodata)

    fig, ax = plt.subplots(1, 1, figsize=figsize)

    extent = None
    if data.bounds:
        b = data.bounds
        extent = [b.left, b.right, b.bottom, b.top]

    im = ax.imshow(arr, cmap=cmap, vmin=vmin, vmax=vmax, extent=extent)
    plt.colorbar(im, ax=ax, shrink=0.7)

    if title:
        ax.set_title(title)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")

    if save_path:
        out = config.resolve_output(str(save_path))
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150, bbox_inches="tight")

    return fig


def plot_rgb(
    data: RasterDataset,
    config: PipelineConfig,
    *,
    red_idx: int = 0,
    green_idx: int = 1,
    blue_idx: int = 2,
    title: str | None = None,
    brightness: float = 1.0,
    figsize: tuple[int, int] = (10, 8),
    save_path: str | Path | None = None,
) -> Figure:
    """Plot an RGB composite from three raster bands.

    Parameters
    ----------
    data : RasterDataset
        Must contain at least 3 bands.
    config : PipelineConfig
        Pipeline configuration.
    red_idx, green_idx, blue_idx : int
        Zero-based band indices for R, G, B.
    title : str | None
        Plot title.
    brightness : float
        Brightness multiplier (> 1 brightens the image).
    figsize : tuple[int, int]
        Figure size in inches.
    save_path : str | Path | None
        If provided, save the figure to this path.

    Returns
    -------
    matplotlib.figure.Figure
    """
    r = data.band(red_idx).astype(np.float32)
    g = data.band(green_idx).astype(np.float32)
    b = data.band(blue_idx).astype(np.float32)

    rgb = np.stack([r, g, b], axis=-1)

    # Normalise to [0, 1]
    p2, p98 = np.nanpercentile(rgb, [2, 98])
    rgb = np.clip((rgb - p2) / (p98 - p2) * brightness, 0, 1)

    fig, ax = plt.subplots(1, 1, figsize=figsize)

    extent = None
    if data.bounds:
        bnd = data.bounds
        extent = [bnd.left, bnd.right, bnd.bottom, bnd.top]

    ax.imshow(rgb, extent=extent)

    if title:
        ax.set_title(title)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")

    if save_path:
        out = config.resolve_output(str(save_path))
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150, bbox_inches="tight")

    return fig


def plot_comparison(
    before: RasterDataset,
    after: RasterDataset,
    config: PipelineConfig,
    *,
    band_idx: int = 0,
    cmap: str = "RdYlGn",
    titles: tuple[str, str] = ("Before", "After"),
    figsize: tuple[int, int] = (16, 6),
    save_path: str | Path | None = None,
) -> Figure:
    """Side-by-side comparison of two rasters.

    Parameters
    ----------
    before, after : RasterDataset
        The two rasters to compare.
    config : PipelineConfig
        Pipeline configuration.
    band_idx : int
        Band index to visualise.
    cmap : str
        Matplotlib colormap.
    titles : tuple[str, str]
        Subplot titles.
    figsize : tuple[int, int]
        Figure size.
    save_path : str | Path | None
        Output path.

    Returns
    -------
    matplotlib.figure.Figure
    """
    arr_b = before.band(band_idx).astype(np.float32)
    arr_a = after.band(band_idx).astype(np.float32)
    nodata = config.nodata

    arr_b = np.ma.masked_equal(arr_b, nodata)
    arr_a = np.ma.masked_equal(arr_a, nodata)

    vmin = min(np.nanmin(arr_b), np.nanmin(arr_a))
    vmax = max(np.nanmax(arr_b), np.nanmax(arr_a))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)

    im1 = ax1.imshow(arr_b, cmap=cmap, vmin=vmin, vmax=vmax)
    ax1.set_title(titles[0])
    plt.colorbar(im1, ax=ax1, shrink=0.7)

    im2 = ax2.imshow(arr_a, cmap=cmap, vmin=vmin, vmax=vmax)
    ax2.set_title(titles[1])
    plt.colorbar(im2, ax=ax2, shrink=0.7)

    if save_path:
        out = config.resolve_output(str(save_path))
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150, bbox_inches="tight")

    return fig


def plot_histogram(
    data: RasterDataset,
    config: PipelineConfig,
    *,
    band_idx: int = 0,
    bins: int = 100,
    title: str | None = None,
    figsize: tuple[int, int] = (8, 5),
    save_path: str | Path | None = None,
) -> Figure:
    """Plot a histogram of raster values.

    Parameters
    ----------
    data : RasterDataset
        Input raster.
    config : PipelineConfig
        Pipeline configuration.
    band_idx : int
        Band to plot.
    bins : int
        Number of bins.
    title : str | None
        Plot title.
    figsize : tuple[int, int]
        Figure size.
    save_path : str | Path | None
        Output path.

    Returns
    -------
    matplotlib.figure.Figure
    """
    arr = data.band(band_idx).astype(np.float64)
    nodata = data.profile.get("nodata", config.nodata)
    if nodata is not None:
        arr = arr[arr != nodata]

    fig, ax = plt.subplots(1, 1, figsize=figsize)
    ax.hist(arr.ravel(), bins=bins, edgecolor="black", alpha=0.7)
    ax.set_xlabel("Value")
    ax.set_ylabel("Frequency")
    if title:
        ax.set_title(title)

    if save_path:
        out = config.resolve_output(str(save_path))
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150, bbox_inches="tight")

    return fig
