r"""Shared ice-physics pieces used by both inversion stages.

The centerpiece is the **terminus condition**. Following the reference
implementation (danshapero/beardmore ``experiment.ipynb``), the downstream edge
of the model domain is not a calving front at sea level but a boundary held
against a prescribed *downstream thickness* ``h_D``. The membrane stress there
balances the difference between the ice overburden inside the domain and the
overburden implied by ``h_D`` just beyond it:

.. math::

    \int_\Gamma (\tfrac12 \rho_I g h^2 - \tfrac12 \rho_I g h_D^2)\, u\cdot\nu \, ds

``h_D`` is exactly the control whose *history* Stage 2 infers: raising or
lowering the downstream thickness advances or retreats the grounding zone and
changes the flux through it.
"""

import firedrake
from firedrake import inner

from icepack.constants import (
    gravity as g,
    ice_density as ρ_I,
    water_density as ρ_W,
)


def real_constant(mesh, value):
    r"""A spatially-constant field usable inside any adjoint-taped computation.

    A function in the ``"R"`` (real) space. Firedrake 2026 forbids a
    ``firedrake.Constant`` inside pyadjoint-taped code, and icepack solvers reject
    bare floats for fields like fluidity, so this is the portable constant type
    for both the pyadjoint (Stage 1) and tlm_adjoint (Stage 2) paths.
    """
    R = firedrake.FunctionSpace(mesh, "R", 0)
    return firedrake.Function(R).assign(value)


def terminus(**kwargs):
    r"""Downstream-thickness terminus condition for :class:`icepack.models.IceStream`.

    Expects a ``thickness_downstream`` field (``h_D``) in addition to the usual
    flow fields, and is applied by icepack over the ice-front boundary
    (``ice_front_ids`` = every exterior boundary that is neither Dirichlet nor a
    side wall). Passed to the model as ``IceStream(terminus=terminus)`` and fed
    per solve via ``thickness_downstream=h_D``.
    """
    u = kwargs["velocity"]
    h = kwargs["thickness"]
    h_D = kwargs["thickness_downstream"]

    mesh = u.function_space().mesh()
    ν = firedrake.FacetNormal(mesh)
    τ_I = 0.5 * ρ_I * g * h**2
    τ_D = 0.5 * ρ_I * g * h_D**2
    return (τ_I - τ_D) * inner(u, ν)


def smooth_max(a, b, smoothing):
    r"""Smooth approximation to ``max(a, b)`` with a differentiable Hessian.

    ``smoothing`` sets the rounding scale near the kink; as it goes to zero this
    approaches the exact maximum. A hard ``max_value`` has an undefined second
    derivative at the kink, which makes a trust-region (Newton) optimizer's
    Hessian action blow up - so the ramp used inside the adjoint is smoothed.
    """
    return 0.5 * (a + b + firedrake.sqrt((a - b) ** 2 + smoothing**2))


def flotation_ramp(thickness, surface, floor=0.0, smoothing=1.0):
    r"""Effective-pressure factor :math:`\phi = 1 - p_W/p_I`, clamped below.

    Goes to zero as the ice approaches flotation so basal drag switches off
    continuously across the grounding line. ``floor`` keeps :math:`\phi` away
    from zero where a caller needs to divide by it; the divide-by-thickness is
    guarded so ice-free (``h = 0``) nodes give ``0`` rather than ``NaN``.
    ``smoothing`` rounds the two maxima so the ramp is twice differentiable and
    a Newton optimizer can use its Hessian; set it to 0 for the exact ramp.
    """
    safe_h = firedrake.max_value(thickness, 1.0)
    if smoothing:
        elevation = smooth_max(thickness - surface, 0.0, smoothing)
    else:
        elevation = firedrake.max_value(0, thickness - surface)
    p_W = ρ_W * g * elevation
    p_I = ρ_I * g * safe_h
    ratio = 1 - p_W / p_I
    if smoothing:
        return smooth_max(ratio, floor, smoothing * 1e-3)
    return firedrake.max_value(ratio, floor)


def height_above_flotation(thickness, bed):
    r"""Thickness in excess of flotation, meters; zero contour is the GL."""
    return thickness + (ρ_W / ρ_I) * firedrake.min_value(bed, 0)


def grounding_zone_flux(thickness, velocity, boundary_ids):
    r"""Ice-volume flux across a boundary, m^3/yr - the paleo target quantity."""
    mesh = thickness.function_space().mesh()
    ν = firedrake.FacetNormal(mesh)
    ids = tuple(boundary_ids) if not isinstance(boundary_ids, int) else boundary_ids
    return float(
        firedrake.assemble(thickness * inner(velocity, ν) * firedrake.ds(ids))
    )
