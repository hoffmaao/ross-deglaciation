r"""Map plots with a satellite-mosaic backdrop."""

import matplotlib.pyplot as plt
import numpy as np
import rasterio

import geojson

import icepack.datasets

from .config import DomainConfig


def outline_bounds(config: DomainConfig, padding=None):
    r"""Bounding box around a domain outline, in EPSG:3031 meters."""
    from .meshing import read_outline

    padding = config.plot_padding if padding is None else padding
    outline = read_outline(config)
    coords = np.array(list(geojson.utils.coords(outline)))
    return (
        coords[:, 0].min() - padding,
        coords[:, 1].min() - padding,
        coords[:, 0].max() + padding,
        coords[:, 1].max() + padding,
    )


def basemap(config: DomainConfig, **kwargs):
    r"""Axes showing the MOA mosaic over a domain's extent.

    Synthetic domains have no satellite imagery, so this returns plain axes.
    """
    fig, axes = plt.subplots(**kwargs)
    axes.set_aspect("equal")
    if config.synthetic:
        return fig, axes

    xmin, ymin, xmax, ymax = outline_bounds(config)
    image_filename = icepack.datasets.fetch_mosaic_of_antarctica()
    with rasterio.open(image_filename, "r") as image_file:
        window = rasterio.windows.from_bounds(
            left=xmin,
            bottom=ymin,
            right=xmax,
            top=ymax,
            transform=image_file.transform,
        )
        image = image_file.read(indexes=1, window=window, masked=True)
        extent = rasterio.windows.bounds(window, image_file.transform)

    axes.imshow(
        image,
        cmap="Greys_r",
        vmin=12e3,
        vmax=19.38e3,
        extent=(extent[0], extent[2], extent[1], extent[3]),
    )
    axes.tick_params(labelrotation=25)
    return fig, axes
