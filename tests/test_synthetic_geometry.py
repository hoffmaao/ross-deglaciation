r"""The synthetic domain's bed: across-flow confinement and its configuration.

The synthetic outlet is confined by **bed topography**, not by a lateral
boundary condition - a Dirichlet side-wall BC on the dual mixed space cannot be
taped by tlm_adjoint, so the bed has to do the confining. These tests pin the
across-flow form, the parameters that make the walls top out at the domain
edges, and the legacy ``power`` trough that older configs still use.
"""

import dataclasses

import numpy as np
import pytest

import firedrake

from rossdeglac.config import DomainConfig, load_domain
from rossdeglac.synthetic import SyntheticGeometry, bed_elevation


def domain_config(**geometry):
    return DomainConfig(
        name="synthetic",
        synthetic=True,
        inflow_ids=[1],
        terminus_ids=[2],
        side_wall_ids=[3, 4],
        geometry=geometry,
    )


def bed_of(geometry):
    mesh = firedrake.RectangleMesh(
        geometry.nx, geometry.ny, geometry.Lx, geometry.Ly
    )
    return bed_elevation(mesh, geometry, firedrake.FunctionSpace(mesh, "CG", 2))


def sample(bed, x, y):
    return np.array([float(bed.at([x, yy])) for yy in y])


@pytest.fixture(scope="module")
def shipped():
    r"""The geometry an end user gets from ``domains/synthetic.toml``."""
    return SyntheticGeometry.from_config(load_domain("synthetic"))


def test_shipped_domain_is_confined(shipped):
    assert shipped.wall_profile == "confined"
    assert shipped.channel_half_width + 2 * shipped.wall_scale <= shipped.Ly / 2


def test_confined_walls_are_the_mismip_sigmoid_pair(shipped):
    r"""bed = ramp + sill + d_c*(sigmoid(y - w_c) + sigmoid(-(y + w_c)))."""
    bed = bed_of(shipped)
    y = np.linspace(0.0, shipped.Ly, 200)
    x = 100e3

    y_r = y - shipped.Ly / 2
    w_c, f_c = shipped.channel_half_width, shipped.wall_scale
    walls = shipped.wall_height * (
        1 / (1 + np.exp(-2 * (y_r - w_c) / f_c))
        + 1 / (1 + np.exp(2 * (y_r + w_c) / f_c))
    )
    ramp = shipped.bed_inland + (shipped.bed_front - shipped.bed_inland) * x / shipped.Lx
    sill = shipped.sill_height * np.exp(
        -(((x - shipped.sill_center) / shipped.sill_width) ** 2)
    )

    # 1 m tolerance: the bed is interpolated onto CG2, the reference is exact.
    assert np.allclose(sample(bed, x, y), ramp + sill + walls, atol=1.0)


def test_channel_floor_is_flat_and_walls_top_out_at_the_domain_edges(shipped):
    r"""No flat plateau flanks: the walls reach full height right at y = 0, Ly."""
    bed = bed_of(shipped)
    y = np.linspace(0.0, shipped.Ly, 400)
    profile = sample(bed, 100e3, y)
    floor = profile.min()

    # Flat to within a couple of meters over the channel, away from the sigmoid
    # tails: a sigmoid is still ~60 m up one wall scale inside the channel edge.
    channel = (
        np.abs(y - shipped.Ly / 2) < shipped.channel_half_width - 3 * shipped.wall_scale
    )
    assert np.ptp(profile[channel]) < 3.0

    for edge in (profile[0], profile[-1]):
        assert edge - floor > 0.99 * shipped.wall_height

    slope = np.gradient(profile, y)
    assert abs(slope[0]) < 5e-3   # m per m, i.e. under 5 m/km: crested, not still rising
    assert abs(slope[-1]) < 5e-3


def test_along_flow_ramp_and_sill_are_unchanged_by_the_walls(shipped):
    bed = bed_of(shipped)
    x = np.linspace(0.0, shipped.Lx, 200)
    centerline = np.array([float(bed.at([xi, shipped.Ly / 2])) for xi in x])
    expected = (
        shipped.bed_inland + (shipped.bed_front - shipped.bed_inland) * x / shipped.Lx
        + shipped.sill_height
        * np.exp(-(((x - shipped.sill_center) / shipped.sill_width) ** 2))
    )
    assert np.allclose(centerline, expected, atol=1.0)


def test_legacy_power_profile_still_builds():
    geometry = SyntheticGeometry(
        Ly=40e3, ny=24, wall_profile="power", wall_height=400.0, wall_exponent=4.0
    )
    bed = bed_of(geometry)
    y = np.linspace(0.0, geometry.Ly, 200)
    profile = sample(bed, 100e3, y)

    ŷ = (y - geometry.Ly / 2) / (geometry.Ly / 2)
    walls = geometry.wall_height * np.abs(ŷ) ** geometry.wall_exponent
    assert np.allclose(profile - profile.min(), walls, atol=1.0)


def test_unknown_wall_profile_is_rejected():
    with pytest.raises(ValueError, match="unknown wall_profile"):
        SyntheticGeometry(wall_profile="confied")


def test_domain_too_narrow_for_its_walls_is_rejected():
    r"""Silent loss of confinement is the failure mode this guards against."""
    with pytest.raises(ValueError, match="no room to rise"):
        SyntheticGeometry(Ly=40e3, channel_half_width=18e3, wall_scale=4e3)


@pytest.mark.parametrize(
    "geometry, unused",
    [
        ({"wall_profile": "confined", "wall_exponent": 4.0}, "wall_exponent"),
        ({"wall_profile": "power", "channel_half_width": 18e3}, "channel_half_width"),
        ({"wall_profile": "power", "wall_scale": 4e3}, "wall_scale"),
    ],
)
def test_keys_from_the_other_wall_profile_are_rejected(geometry, unused):
    with pytest.raises(ValueError, match=unused):
        SyntheticGeometry.from_config(domain_config(**geometry))


def test_power_profile_ignores_the_confined_width_check():
    r"""The legacy trough has no channel floor, so the width rule must not apply."""
    geometry = dataclasses.replace(
        SyntheticGeometry(), wall_profile="power", Ly=40e3, ny=24
    )
    assert geometry.wall_profile == "power"
    assert bed_of(geometry) is not None
