r"""Observational fields interpolated onto a domain mesh.

Everything here is *modern* observation: BedMachine geometry and MEaSUREs
surface velocity. Paleo constraints - grounding-zone markers and cosmogenic
exposure ages - live in :mod:`rossdeglac.constraints`.
"""

import dataclasses

import rasterio

import firedrake

import icepack
import icepack.datasets

from .config import DomainConfig


@dataclasses.dataclass
class Observations:
    r"""Modern-day fields on a single mesh."""

    mesh: object
    Q: object
    V: object
    #: Ice thickness, meters.
    thickness: object
    #: Bed elevation, meters relative to sea level.
    bed: object
    #: Surface elevation, meters.
    surface: object
    #: Observed surface velocity, meters/year.
    velocity: object

    @property
    def area(self):
        return firedrake.assemble(firedrake.Constant(1.0) * firedrake.dx(self.mesh))


def load_observations(mesh, config: DomainConfig, degree: int = 2) -> Observations:
    r"""Interpolate BedMachine and MEaSUREs onto ``mesh``.

    For synthetic domains this instead returns the idealized fields defined by
    the domain's ``[geometry]`` block.
    """
    if config.synthetic:
        from .synthetic import synthetic_observations

        return synthetic_observations(mesh, config, degree=degree)

    Q = firedrake.FunctionSpace(mesh, family="CG", degree=degree)
    V = firedrake.VectorFunctionSpace(mesh, family="CG", degree=degree)

    bedmachine = icepack.datasets.fetch_bedmachine_antarctica()
    with rasterio.open(f"netcdf:{bedmachine}:thickness", "r") as thickness_file:
        h = icepack.interpolate(thickness_file, Q)
    with rasterio.open(f"netcdf:{bedmachine}:bed", "r") as bed_file:
        bed = icepack.interpolate(bed_file, Q)

    # NOTE: the original notebooks used `s = h + bed`, which is wrong wherever
    # the ice is afloat. `compute_surface` applies the flotation criterion.
    s = icepack.compute_surface(thickness=h, bed=bed)

    measures = icepack.datasets.fetch_measures_antarctica()
    with rasterio.open(f"netcdf:{measures}:VX", "r") as vx_file, rasterio.open(
        f"netcdf:{measures}:VY", "r"
    ) as vy_file:
        u_obs = icepack.interpolate((vx_file, vy_file), V)

    return Observations(
        mesh=mesh, Q=Q, V=V, thickness=h, bed=bed, surface=s, velocity=u_obs
    )
