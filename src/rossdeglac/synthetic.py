r"""An idealized outlet glacier with a known answer.

The point of this domain is problem formulation. On a real glacier we never see
the friction field, the past grounding-zone history, or the flux - so we cannot
tell whether an inversion that fits the data has actually recovered them. Here
we choose the truth, generate pseudo-observations of exactly the kind we plan to
use (grounding-zone markers and exposure ages), and check whether the inverse
machinery gets the truth back.

Geometry is a confined trough, flowing in :math:`+x` from an interior boundary
towards a floating tongue:

* along flow, a linear ramp from above sea level to well below it, plus a
  Gaussian **sill**;
* across flow, a flat-bottomed channel bounded by valley walls that top out at
  the domain edges, so the **bed** confines the ice rather than a lateral
  boundary condition (see :func:`bed_elevation`).

The sill matters. It creates a local bed high where a grounding line can sit
stably, with a retrograde section upstream of it where retreat runs away. Two
retreat histories - one that pauses on the sill for millennia and one that does
not - can produce nearly the same modern geometry, so this is the discrimination
problem the paleo constraints exist to solve.
"""

import dataclasses
import typing

import numpy as np

import firedrake
from firedrake import Constant, as_vector, exp, inner, max_value, sqrt

import icepack
from icepack.constants import (
    gravity as g,
    ice_density as ρ_I,
    water_density as ρ_W,
    weertman_sliding_law as m,
)

from .config import DomainConfig
from .observations import Observations


#: Geometry keys that only mean anything under one ``wall_profile``.
_PROFILE_ONLY_KEYS = {
    "confined": frozenset({"channel_half_width", "wall_scale"}),
    "power": frozenset({"wall_exponent"}),
}


@dataclasses.dataclass(frozen=True)
class SyntheticGeometry:
    r"""Knobs for the idealized trough. All lengths in meters."""

    Lx: float = 200e3
    #: Width chosen so the confining walls top out right at the domain edges -
    #: a valley basin with no flat plateau flanks outside it.
    Ly: float = 56e3
    nx: int = 100
    ny: int = 32

    #: Bed elevation at the inflow boundary.
    bed_inland: float = 300.0
    #: Bed elevation at the ice front.
    bed_front: float = -800.0
    #: Height of the sill above the linear ramp.
    sill_height: float = 400.0
    #: Along-flow position of the sill crest.
    sill_center: float = 120e3
    #: Along-flow half-width of the sill.
    sill_width: float = 20e3
    #: Across-flow bed profile: ``"confined"`` for MISMIP+-style sigmoid valley
    #: walls (topographic confinement, the default), or ``"power"`` for the
    #: legacy ``wall_height * |y_hat|**wall_exponent`` trough.
    wall_profile: str = "confined"
    #: Height of the trough walls above the trough floor.
    wall_height: float = 500.0
    #: Exponent controlling wall steepness; ``"power"`` profile only.
    wall_exponent: float = 4.0
    #: Half-width of the flat channel floor, meters (``"confined"`` only). The
    #: walls rise outside ``|y - Ly/2| > channel_half_width``.
    channel_half_width: float = 18e3
    #: Length scale over which the confining walls rise, meters
    #: (``"confined"`` only; MISMIP+ uses 4 km).
    wall_scale: float = 4e3

    #: Surface elevation at the inflow boundary, initial condition.
    surface_inland: float = 2100.0
    #: Surface elevation at the ice front, initial condition.
    surface_front: float = 60.0
    #: Exponent of the along-flow surface profile; 1 is linear, >1 flattens
    #: the profile towards the terminus.
    surface_exponent: float = 1.2
    #: Minimum ice thickness in the initial state, meters.
    min_thickness: float = 30.0

    #: Fraction of the driving stress balanced by basal drag in the truth.
    balance_fraction: float = 0.95
    #: Floor on the flotation ramp when constructing the true friction.
    ramp_floor: float = 0.05
    #: Number of Gaussian sticky spots in the true friction field.
    sticky_count: int = 8
    #: RNG seed for the random sticky-spot layout (reproducible truth).
    sticky_seed: int = 0
    #: Mean fractional amplitude of a sticky spot; in the random layout each
    #: spot's amplitude is drawn in ``[0.5, 1.5]`` times this, and under
    #: ``sticky_centers`` every spot takes it as-is.
    sticky_amplitude: float = 0.6
    #: Mean radius of a sticky spot; in the random layout each spot's radius is
    #: drawn in ``[0.6, 1.4]`` times this, and under ``sticky_centers`` every
    #: spot takes it as-is.
    sticky_radius: float = 12e3
    #: Light keep-out margin from the domain edges for spot *centers*; defaults
    #: to one mean radius. Spots may still partially overlap the boundary, which
    #: is allowed - this only stops centers from landing on the edge.
    sticky_margin: typing.Optional[float] = None
    #: Explicit ``(x, y)`` spot centers overriding the random layout, if given.
    sticky_centers: typing.Optional[list] = None

    #: Depth-averaged ice temperature, Kelvin.
    temperature: float = 260.0
    #: Inflow speed used to scale the initial velocity guess.
    velocity_inland: float = 20.0
    #: Terminus speed used to scale the initial velocity guess.
    velocity_front: float = 800.0

    def __post_init__(self):
        if self.wall_profile not in _PROFILE_ONLY_KEYS:
            raise ValueError(
                f"unknown wall_profile {self.wall_profile!r}; "
                f"expected one of {sorted(_PROFILE_ONLY_KEYS)}"
            )
        if self.wall_profile != "confined":
            return
        if self.channel_half_width + 2 * self.wall_scale > self.Ly / 2:
            raise ValueError(
                f"channel_half_width {self.channel_half_width} plus two wall "
                f"scales (2 x {self.wall_scale}) exceeds the domain half-width "
                f"{self.Ly / 2}, so the confining walls have no room to rise. "
                "With channel_half_width >= Ly/2 both sigmoids stay on their "
                "flat tails, the across-flow bed is effectively flat, and the "
                "confinement silently disappears - the channel then flows like "
                "an unconfined slab. Widen Ly or narrow channel_half_width."
            )

    @staticmethod
    def from_config(config: DomainConfig) -> "SyntheticGeometry":
        fields = {f.name for f in dataclasses.fields(SyntheticGeometry)}
        unknown = set(config.geometry) - fields
        if unknown:
            raise ValueError(f"unknown [geometry] keys: {sorted(unknown)}")
        geometry = SyntheticGeometry(**config.geometry)
        inapplicable = sorted(
            (key, profile)
            for profile, keys in _PROFILE_ONLY_KEYS.items()
            if profile != geometry.wall_profile
            for key in keys & set(config.geometry)
        )
        if inapplicable:
            detail = ", ".join(
                f"{key} (wall_profile {profile!r} only)" for key, profile in inapplicable
            )
            raise ValueError(
                f"[geometry] keys set here do not apply under wall_profile "
                f"{geometry.wall_profile!r} and would be silently ignored: {detail}"
            )
        return geometry

    def sticky_bumps(self) -> list:
        r"""``(x, y, amplitude, radius)`` for each sticky spot.

        Random by default - ``sticky_count`` spots placed uniformly over the
        domain interior with per-spot amplitude and radius jittered around the
        configured means - but reproducible: the layout is a pure function of
        ``sticky_seed``, so the synthetic "truth" is fixed for a given config.
        Passing ``sticky_centers`` (explicit ``(x, y)`` pairs) overrides the
        random layout.

        ``sticky_margin`` keeps spot *centers* off the domain edges; it is not a
        no-clipping guarantee. A spot whose drawn radius exceeds the margin still
        overlaps the boundary, which is allowed here.
        """
        if self.sticky_centers is not None:
            return [
                (cx, cy, self.sticky_amplitude, self.sticky_radius)
                for cx, cy in self._validated_centers()
            ]
        margin = self.sticky_margin if self.sticky_margin is not None else self.sticky_radius
        if margin >= self.Lx / 2 or margin >= self.Ly / 2:
            raise ValueError(
                f"sticky spot keep-out margin {margin} leaves no interior in a "
                f"{self.Lx} x {self.Ly} domain; it must be smaller than half of "
                "each side length"
            )
        rng = np.random.RandomState(self.sticky_seed)
        bumps = []
        for _ in range(self.sticky_count):
            cx = rng.uniform(margin, self.Lx - margin)
            cy = rng.uniform(margin, self.Ly - margin)
            amp = self.sticky_amplitude * rng.uniform(0.5, 1.5)
            rad = self.sticky_radius * rng.uniform(0.6, 1.4)
            bumps.append((cx, cy, amp, rad))
        return bumps

    def _validated_centers(self) -> list:
        r"""``sticky_centers`` as ``(x, y)`` floats inside the domain."""
        form = (
            "sticky_centers must be a sequence of (x, y) pairs, e.g. "
            "[[50e3, 20e3], [95e3, 12e3]]"
        )
        centers = []
        for entry in self.sticky_centers:
            if isinstance(entry, (str, bytes)) or not hasattr(entry, "__len__"):
                raise ValueError(f"{form}; got the entry {entry!r}")
            if len(entry) != 2:
                raise ValueError(f"{form}; got the {len(entry)}-element entry {entry!r}")
            cx, cy = (float(component) for component in entry)
            if not (0.0 <= cx <= self.Lx and 0.0 <= cy <= self.Ly):
                raise ValueError(
                    f"sticky spot center {(cx, cy)} lies outside the "
                    f"[0, {self.Lx}] x [0, {self.Ly}] domain"
                )
            centers.append((cx, cy))
        return centers


def build_synthetic_mesh(config: DomainConfig):
    r"""A rectangular trough mesh.

    Boundary markers follow Firedrake's ``RectangleMesh`` convention:
    1 = inflow (``x = 0``), 2 = ice front (``x = Lx``), 3 and 4 = side walls.
    """
    geometry = SyntheticGeometry.from_config(config)
    return firedrake.RectangleMesh(
        geometry.nx, geometry.ny, geometry.Lx, geometry.Ly, name=config.name
    )


def bed_elevation(mesh, geometry: SyntheticGeometry, Q):
    r"""Bed: along-flow ramp + sill, with across-flow valley confinement.

    The along-flow profile is unchanged (a linear ramp from above to below sea
    level plus a Gaussian sill - the grounding-line testbed). The across-flow
    profile is either

    * ``"confined"`` (default): the MISMIP+ across-flow form - a flat channel
      floor of half-width ``channel_half_width`` bounded by sigmoid walls that
      rise ``wall_height`` over a length ``wall_scale``. This **topographically
      confines** the ice: it cannot flow up over the walls, so the margins thin
      to zero against rising bed with no lateral boundary condition (which
      matters because a Dirichlet side-wall BC cannot be taped by tlm_adjoint).
      The domain width should end where the walls top out, so there are no flat
      plateau flanks outside the valley.
    * ``"power"``: the legacy ``wall_height * |y_hat|**wall_exponent`` trough.
    """
    x, y = firedrake.SpatialCoordinate(mesh)

    ramp = geometry.bed_inland + (geometry.bed_front - geometry.bed_inland) * x / geometry.Lx
    sill = geometry.sill_height * exp(
        -(((x - geometry.sill_center) / geometry.sill_width) ** 2)
    )

    if geometry.wall_profile == "confined":
        w_c = Constant(geometry.channel_half_width)
        f_c = Constant(geometry.wall_scale)
        y_r = y - geometry.Ly / 2
        walls = geometry.wall_height * (
            1 / (1 + exp(-2 * (y_r - w_c) / f_c))
            + 1 / (1 + exp(+2 * (y_r + w_c) / f_c))
        )
    elif geometry.wall_profile == "power":
        ŷ = (y - geometry.Ly / 2) / (geometry.Ly / 2)
        # abs() so a non-even exponent doesn't invert one wall or (for a
        # fractional exponent) produce NaN over the y < Ly/2 half.
        walls = geometry.wall_height * abs(ŷ) ** geometry.wall_exponent
    else:
        raise ValueError(
            f"unknown wall_profile {geometry.wall_profile!r}; "
            "expected 'confined' or 'power'"
        )

    return firedrake.Function(Q).interpolate(ramp + sill + walls)


def sticky_spots(mesh, geometry: SyntheticGeometry):
    r"""Multiplicative perturbation to the background friction, unit mean.

    A sum of randomly placed Gaussian bumps (see
    :meth:`SyntheticGeometry.sticky_bumps`), normalized to a domain mean of
    exactly one. It perturbs the background friction rather than rescaling it:
    bump centers are stickier than the background and the gaps between bumps
    slightly more slippery, so the mean drag - and with it the target speed the
    background was calibrated against - is preserved however many bumps overlap.
    """
    x, y = firedrake.SpatialCoordinate(mesh)
    expr = Constant(1.0)
    for cx, cy, amp, rad in geometry.sticky_bumps():
        r2 = (x - cx) ** 2 + (y - cy) ** 2
        expr = expr + amp * exp(-r2 / rad**2)
    area = firedrake.assemble(Constant(1.0) * firedrake.dx(mesh))
    mean = firedrake.assemble(expr * firedrake.dx(mesh)) / area
    return expr / Constant(mean)


def target_speed(mesh, geometry: SyntheticGeometry):
    r"""The speed profile the truth is constructed to produce."""
    x, _ = firedrake.SpatialCoordinate(mesh)
    return geometry.velocity_inland + (
        geometry.velocity_front - geometry.velocity_inland
    ) * (x / geometry.Lx) ** 2


def true_friction(mesh, geometry: SyntheticGeometry, Q):
    r"""The sliding coefficient we are trying to recover.

    Built the way the icepack synthetic-ice-stream demo builds one: choose the
    fraction of driving stress that basal drag should carry, and invert the
    Weertman law for the coefficient that gives a target speed. A field of
    sticky spots is then multiplied in (see :func:`sticky_spots`), so the truth
    has structure at a length scale the inversion should be able to resolve but
    did not put there itself.

    Deriving the friction from the geometry - rather than picking an absolute
    number - keeps velocities physically sensible when the geometry is retuned.

    The flotation ramp is divided back out. Basal drag in the momentum balance
    is :math:`C\phi`, not :math:`C`, and :math:`\phi` falls to a few percent
    near the grounding line; building ``C`` against the bare driving stress
    would leave the lower glacier with a small fraction of the drag intended and
    send it flowing at tens of km/yr. ``ramp_floor`` keeps the division from
    blowing up where the ice is at flotation, and is where the truth stops being
    exactly in balance - on the shelf, which carries no basal drag anyway.
    """
    from .physics import flotation_ramp

    b, h, s = initial_geometry(mesh, geometry, Q)
    τ_d = -ρ_I * g * h * firedrake.grad(s)
    τ = sqrt(inner(τ_d, τ_d))
    u = target_speed(mesh, geometry)
    φ = max_value(flotation_ramp(h, s), geometry.ramp_floor)
    expr = (
        Constant(geometry.balance_fraction)
        * τ
        / u ** (1 / m)
        / φ
        * sticky_spots(mesh, geometry)
    )
    return firedrake.Function(Q).interpolate(expr)


def initial_geometry(mesh, geometry: SyntheticGeometry, Q):
    r"""Starting bed, thickness and surface.

    The **surface** is prescribed as a function of along-flow distance only, and
    thickness follows from the bed. Real ice surfaces are smooth where the bed is
    rough, and this trough has 500 m walls: prescribing thickness instead leaves
    the surface 500 m higher at the margins than mid-channel, which produces an
    enormous cross-flow driving stress and blows the model up on the first step.

    Flotation is then applied, which is what puts the grounding line somewhere
    interior rather than at the terminus.
    """
    x, _ = firedrake.SpatialCoordinate(mesh)
    b = bed_elevation(mesh, geometry, Q)
    ξ = x / geometry.Lx
    # Guard the base: at x = Lx exactly, floating point can make (1 - ξ) a tiny
    # negative number, and a negative base raised to a fractional exponent is
    # NaN - which the thickness floor below then silently pins to min_thickness,
    # degenerating the whole terminus. Clamp to >= 0 first.
    downflow = max_value(1 - ξ, 0.0)
    s_expr = geometry.surface_front + (
        geometry.surface_inland - geometry.surface_front
    ) * downflow ** geometry.surface_exponent
    h = firedrake.Function(Q).interpolate(
        max_value(s_expr - b, geometry.min_thickness)
    )
    s = icepack.compute_surface(thickness=h, bed=b)
    return b, h, s


def synthetic_observations(mesh, config: DomainConfig, degree: int = 2) -> Observations:
    r"""Pseudo-observations of the idealized glacier.

    The velocity is the diagnostic solution under the *true* friction field, so
    an inversion run against these observations should recover
    :func:`true_friction`.
    """
    geometry = SyntheticGeometry.from_config(config)
    Q = firedrake.FunctionSpace(mesh, "CG", degree)
    V = firedrake.VectorFunctionSpace(mesh, "CG", degree)

    b, h, s = initial_geometry(mesh, geometry, Q)
    C = true_friction(mesh, geometry, Q)
    u_guess = firedrake.Function(V).interpolate(
        as_vector((target_speed(mesh, geometry), 0))
    )

    u = solve_velocity(config, geometry, h, s, C, u_guess)

    return Observations(
        mesh=mesh, Q=Q, V=V, thickness=h, bed=b, surface=s, velocity=u
    )


def solve_velocity(config: DomainConfig, geometry: SyntheticGeometry, h, s, C, u_guess):
    r"""Diagnostic solve with the terminus condition and a flotation-ramped law.

    The downstream thickness is the initial thickness itself, so the terminus is
    in balance with the starting geometry - the same convention Stage 1 uses.
    """
    import icepack.models.friction
    import icepack.solvers

    from .inverse import DIAGNOSTIC_SOLVER_PARAMETERS
    from .meshing import boundary_roles
    from .physics import flotation_ramp, terminus

    def friction(**kwargs):
        return icepack.models.friction.bed_friction(
            velocity=kwargs["velocity"],
            friction=kwargs["friction"]
            * flotation_ramp(kwargs["thickness"], kwargs["surface"]),
        )

    model = icepack.models.IceStream(friction=friction, terminus=terminus)
    roles = boundary_roles(config, h.function_space().mesh())
    solver = icepack.solvers.FlowSolver(
        model,
        dirichlet_ids=roles["inflow"],
        side_wall_ids=roles["side_wall"],
        diagnostic_solver_type="petsc",
        diagnostic_solver_parameters=DIAGNOSTIC_SOLVER_PARAMETERS,
    )
    A = icepack.rate_factor(Constant(geometry.temperature))
    return solver.diagnostic_solve(
        velocity=u_guess,
        thickness=h,
        surface=s,
        fluidity=A,
        friction=C,
        thickness_downstream=h,
    )


def sample_pseudo_observations(history, geometry: SyntheticGeometry):
    r"""Turn a known history into the observations we would actually collect.

    Exposure samples sit on the trough walls, where nunataks emerge as the ice
    thins. Grounding-zone markers sit along the centerline, where cores would be
    taken from the sea floor. Each is evaluated against the true history, so a
    misfit computed on the same history is a self-consistency check.
    """
    from .constraints import (
        ConstraintSet,
        ExposureSample,
        GroundingZoneMarker,
        predict_deglaciation_age,
        predict_grounded,
        surface_elevation_at,
    )

    y_wall = geometry.Ly * 0.9
    exposure = []
    for index, x in enumerate(np.linspace(30e3, 140e3, 5)):
        lgm_surface = float(surface_elevation_at(history[0][1], [(x, y_wall)])[0])
        # Partway down the LGM surface, so it deglaciates inside the interval.
        sample = ExposureSample(
            name=f"nunatak-{index}",
            x=float(x),
            y=y_wall,
            elevation=lgm_surface - 150.0,
            age=float("nan"),
            age_error=200.0,
        )
        sample.age = predict_deglaciation_age(history, sample)
        if not np.isnan(sample.age):
            exposure.append(sample)

    markers = []
    stride = max(1, len(history) // 3)
    for index, x in enumerate(np.linspace(100e3, 190e3, 4)):
        for age, _ in history[::stride]:
            marker = GroundingZoneMarker(
                name=f"core-{index}@{age:.0f}",
                x=float(x),
                y=geometry.Ly / 2,
                age=float(age),
                grounded=False,
                age_error=300.0,
            )
            grounded = predict_grounded(history, marker)
            if grounded is None:
                continue
            marker.grounded = grounded
            markers.append(marker)

    return ConstraintSet(exposure=exposure, grounding_zone=markers)
