"""Command-line interface for terrapipe."""

from __future__ import annotations

from pathlib import Path

import click


@click.group()
@click.version_option(package_name="terrapipe")
def main() -> None:
    """terrapipe — Reproducible geospatial processing pipelines."""


@main.command()
@click.argument("paths", nargs=-1, required=True, type=click.Path(exists=True))
@click.option("--band", "-b", default=0, type=int, help="Band index to inspect.")
def info(paths: tuple[str, ...], band: int) -> None:
    """Print raster file metadata and basic statistics."""
    import numpy as np
    import rasterio

    for p in paths:
        with rasterio.open(p) as src:
            click.echo(f"--- {p} ---")
            click.echo(f"  Driver:     {src.driver}")
            click.echo(f"  CRS:        {src.crs}")
            click.echo(f"  Size:       {src.width} x {src.height}")
            click.echo(f"  Bands:      {src.count}")
            click.echo(f"  Dtype:      {src.dtypes[0]}")
            click.echo(f"  Bounds:     {src.bounds}")
            click.echo(f"  Resolution: {src.res}")

            if band < src.count:
                arr = src.read(band + 1).astype(np.float64)
                nodata = src.nodata
                if nodata is not None:
                    arr = arr[arr != nodata]
                click.echo(f"  Band {band} stats:")
                click.echo(f"    Min:    {np.nanmin(arr):.4f}")
                click.echo(f"    Max:    {np.nanmax(arr):.4f}")
                click.echo(f"    Mean:   {np.nanmean(arr):.4f}")
                click.echo(f"    Std:    {np.nanstd(arr):.4f}")


@main.command()
@click.argument("red_path", type=click.Path(exists=True))
@click.argument("nir_path", type=click.Path(exists=True))
@click.option(
    "--output", "-o", required=True, type=click.Path(), help="Output GeoTIFF."
)
def ndvi(red_path: str, nir_path: str, output: str) -> None:
    """Compute NDVI from red and NIR bands."""
    from terrapipe import Pipeline, PipelineConfig
    from terrapipe.io.readers import read_raster
    from terrapipe.io.writers import write_raster
    from terrapipe.processing.indices import ndvi as compute_ndvi

    cfg = PipelineConfig(work_dir=Path("."), overwrite=True)
    pipe = (
        Pipeline(name="NDVI", config=cfg)
        .add("Read bands", read_raster, paths=[red_path, nir_path])
        .add("Compute NDVI", compute_ndvi, red_idx=0, nir_idx=1)
        .add("Write output", write_raster, path=output)
    )
    pipe.run()
    click.echo(f"NDVI written to {output}")


@main.command()
@click.argument("input_path", type=click.Path(exists=True))
@click.option("--dst-crs", "-c", required=True, help="Target CRS (e.g. EPSG:32633).")
@click.option(
    "--output", "-o", required=True, type=click.Path(), help="Output GeoTIFF."
)
@click.option("--resampling", "-r", default="bilinear", help="Resampling method.")
def reproject(input_path: str, dst_crs: str, output: str, resampling: str) -> None:
    """Reproject a raster to a different CRS."""
    from terrapipe import Pipeline, PipelineConfig
    from terrapipe.io.readers import read_single_raster
    from terrapipe.io.writers import write_raster
    from terrapipe.processing.reproject import reproject_raster

    cfg = PipelineConfig(work_dir=Path("."), overwrite=True)
    pipe = (
        Pipeline(name="Reproject", config=cfg)
        .add("Read raster", read_single_raster, path=input_path)
        .add("Reproject", reproject_raster, dst_crs=dst_crs, resampling=resampling)
        .add("Write output", write_raster, path=output)
    )
    pipe.run()
    click.echo(f"Reprojected raster written to {output}")


@main.command()
@click.argument("input_path", type=click.Path(exists=True))
@click.option(
    "--geometry",
    "-g",
    required=True,
    type=click.Path(exists=True),
    help="Vector file for clipping.",
)
@click.option(
    "--output", "-o", required=True, type=click.Path(), help="Output GeoTIFF."
)
def clip(input_path: str, geometry: str, output: str) -> None:
    """Clip a raster to a vector geometry."""
    from terrapipe import Pipeline, PipelineConfig
    from terrapipe.io.readers import read_single_raster
    from terrapipe.io.writers import write_raster
    from terrapipe.processing.clip import clip_to_geometry

    cfg = PipelineConfig(work_dir=Path("."), overwrite=True)
    pipe = (
        Pipeline(name="Clip", config=cfg)
        .add("Read raster", read_single_raster, path=input_path)
        .add("Clip", clip_to_geometry, geometry_path=geometry)
        .add("Write output", write_raster, path=output)
    )
    pipe.run()
    click.echo(f"Clipped raster written to {output}")
