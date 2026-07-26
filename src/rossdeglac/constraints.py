r"""Paleo constraints: forward operators now, data ingest later.

The two observation types this project is built around both constrain *when the
ice was somewhere*, not what it was doing:

**Grounding-zone markers.** Marine sediment and biochemical facies in cores from
the Ross embayment record whether a site was sub-glacial, sub-ice-shelf or open
marine at a given time. Each core is a constraint of the form "the grounding
line was seaward/landward of this point at this time".

**Cosmogenic exposure ages.** A sample from a bedrock surface or erratic at a
known elevation on a nunatak dates the moment that point emerged from the ice.
Each sample is a constraint of the form "the ice surface fell below this
elevation at this time".

Both are *threshold-crossing* observations of a model history rather than
measurements of a model field at a moment. The operators here take a simulated
history and predict what each instrument would have recorded, which is the form
a misfit functional needs.

Nothing here reads real data yet - that is deliberate, so the interface is fixed
by the physics rather than by whatever file format the first dataset arrives in.
:func:`load_constraints` is the single seam to implement when it does.
"""

import dataclasses
import typing

import numpy as np

import firedrake
from firedrake import Constant, ds, dx, inner

from icepack.constants import ice_density as ρ_I, water_density as ρ_W


# --------------------------------------------------------------------------
# Model diagnostics
# --------------------------------------------------------------------------


from .physics import height_above_flotation  # noqa: F401  (re-exported)


def grounded_fraction(state) -> float:
    r"""Fraction of the domain area that is grounded."""
    mesh = state.mesh
    Q = state.thickness.function_space()
    haf = firedrake.Function(Q).interpolate(
        height_above_flotation(state.thickness, state.bed)
    )
    grounded = firedrake.Function(Q).interpolate(
        firedrake.conditional(haf > 0, 1.0, 0.0)
    )
    area = firedrake.assemble(Constant(1.0) * dx(mesh))
    return float(firedrake.assemble(grounded * dx) / area)


def grounding_line_position(state, y: float, xs: np.ndarray) -> float:
    r"""Seaward-most along-flow position still grounded, on the line ``y``.

    ``xs`` is ordered inflow -> terminus. Returns the largest ``x`` still
    grounded (the seaward-most grounded/afloat crossing), interpolated on the
    height-above-flotation field; ``nan`` if the whole line is grounded or the
    whole line is afloat. On a pinned-sill state this is the sill grounding
    line, not the upstream one - the choice matters because a thinned retrograde
    reach can produce grounded/afloat/grounded-on-sill/afloat.
    """
    Q = state.thickness.function_space()
    haf = firedrake.Function(Q).interpolate(
        height_above_flotation(state.thickness, state.bed)
    )
    points = np.column_stack([xs, np.full_like(xs, y)])
    values = np.array(haf.at(points, dont_raise=True), dtype=float)

    grounded = values > 0
    if np.all(grounded) or not np.any(grounded):
        return float("nan")
    # Seaward-most grounded node, then the crossing just beyond it.
    last_grounded = int(np.max(np.nonzero(grounded)))
    if last_grounded == len(xs) - 1:
        return float(xs[last_grounded])
    x0, x1 = xs[last_grounded], xs[last_grounded + 1]
    v0, v1 = values[last_grounded], values[last_grounded + 1]
    return float(x0 + (x1 - x0) * v0 / (v0 - v1))


def flux_through_gate(state, boundary_id: int) -> float:
    r"""Ice flux across a boundary segment, m^3/yr.

    This is the quantity the whole project is trying to constrain.
    """
    mesh = state.mesh
    n = firedrake.FacetNormal(mesh)
    return float(
        firedrake.assemble(state.thickness * inner(state.velocity, n) * ds(boundary_id))
    )


def surface_elevation_at(state, points) -> np.ndarray:
    r"""Sample the modelled ice surface at map coordinates."""
    values = state.surface.at(np.asarray(points), dont_raise=True)
    return np.array(
        [np.nan if v is None else float(v) for v in np.atleast_1d(values)], dtype=float
    )


# --------------------------------------------------------------------------
# Observations
# --------------------------------------------------------------------------


@dataclasses.dataclass
class ExposureSample:
    r"""A cosmogenic sample: this point deglaciated at this time."""

    name: str
    #: Map coordinates, EPSG:3031 meters (or synthetic domain coordinates).
    x: float
    y: float
    #: Sample elevation above sea level, meters.
    elevation: float
    #: Exposure age, years before present.
    age: float
    #: One-sigma age uncertainty, years.
    age_error: float = 0.0


@dataclasses.dataclass
class GroundingZoneMarker:
    r"""A core site: grounded or not grounded at this time."""

    name: str
    x: float
    y: float
    #: Time of the constraint, years before present.
    age: float
    #: True if the site was grounded ice, False if sub-shelf or open marine.
    grounded: bool
    age_error: float = 0.0


@dataclasses.dataclass
class ConstraintSet:
    exposure: list = dataclasses.field(default_factory=list)
    grounding_zone: list = dataclasses.field(default_factory=list)

    def __len__(self) -> int:
        return len(self.exposure) + len(self.grounding_zone)


# --------------------------------------------------------------------------
# Forward operators: history -> predicted observable
# --------------------------------------------------------------------------


def predict_deglaciation_age(history, sample: ExposureSample) -> float:
    r"""When the modelled surface fell below a sample's elevation.

    Parameters
    ----------
    history
        Sequence of ``(age, state)`` pairs in years before present, ordered
        oldest first.
    sample
        The cosmogenic sample to predict an age for.

    Returns
    -------
    float
        Predicted exposure age in years before present, linearly interpolated
        between the bracketing snapshots. ``nan`` if the modelled surface never
        crosses the sample elevation.
    """
    ages = np.array([age for age, _ in history], dtype=float)
    surfaces = np.array(
        [surface_elevation_at(state, [(sample.x, sample.y)])[0] for _, state in history]
    )

    above = surfaces > sample.elevation
    if np.all(above) or not np.any(above):
        return float("nan")

    index = int(np.argmax(~above))
    if index == 0:
        return float("nan")
    a0, a1 = ages[index - 1], ages[index]
    s0, s1 = surfaces[index - 1], surfaces[index]
    if s0 == s1:
        return float(a1)
    return float(a0 + (a1 - a0) * (s0 - sample.elevation) / (s0 - s1))


def predict_grounded(history, marker: GroundingZoneMarker) -> typing.Optional[bool]:
    r"""Whether the model has the marker site grounded at the marker's age."""
    ages = np.array([age for age, _ in history], dtype=float)
    index = int(np.argmin(np.abs(ages - marker.age)))
    _, state = history[index]

    Q = state.thickness.function_space()
    haf = firedrake.Function(Q).interpolate(
        height_above_flotation(state.thickness, state.bed)
    )
    value = haf.at((marker.x, marker.y), dont_raise=True)
    return None if value is None else bool(value > 0)


def misfit(history, constraints: ConstraintSet) -> dict:
    r"""Summary misfit against a constraint set.

    Exposure ages contribute a chi-square in age; grounding-zone markers
    contribute a count of sites the model puts on the wrong side of the
    grounding line.
    """
    chi2, counted = 0.0, 0
    for sample in constraints.exposure:
        predicted = predict_deglaciation_age(history, sample)
        if np.isnan(predicted):
            continue
        σ = sample.age_error or 1.0
        chi2 += ((predicted - sample.age) / σ) ** 2
        counted += 1

    wrong = 0
    for marker in constraints.grounding_zone:
        predicted = predict_grounded(history, marker)
        if predicted is not None and predicted != marker.grounded:
            wrong += 1

    return {
        "exposure_chi2": chi2,
        "exposure_n": counted,
        "grounding_zone_wrong": wrong,
        "grounding_zone_n": len(constraints.grounding_zone),
    }


def load_constraints(domain: str) -> ConstraintSet:
    r"""Read observed constraints for a domain.

    Not implemented. This is the seam where compiled exposure ages (ICE-D style)
    and Ross core facies interpretations get read in. Until then, build a
    :class:`ConstraintSet` explicitly - see
    ``scripts/synthetic_experiment.py`` for how pseudo-observations are made.
    """
    raise NotImplementedError(
        f"no constraint database yet for {domain!r}; construct a ConstraintSet "
        "directly, or implement this once the compilation exists"
    )
