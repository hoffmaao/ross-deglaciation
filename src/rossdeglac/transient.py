r"""Stage 2 forward model: evolve a glacier under a downstream-thickness history.

The transient is driven by the terminus condition, not by a prescribed melt
rate. Lowering the downstream thickness ``h_D`` at the terminus reduces the
back-stress on the outlet, which speeds it up, thins it, and retreats the
grounding zone; raising ``h_D`` does the reverse. Stage 2
(:mod:`rossdeglac.paleo`) drives this history through its control, the
downstream surface-elevation history ``s_D(t)``, via ``h_D = s_D - bed``.

A "history" here is a list of ``(age, ModelState)`` pairs, ages in years before
present, oldest first - the object the observation operators consume.
"""

import dataclasses
import typing

import numpy as np

import firedrake
from firedrake import Constant

import icepack
import icepack.models.friction
import icepack.solvers

from .config import DomainConfig
from .physics import flotation_ramp, terminus
from .state import ModelState

#: A retreating grounding line on a coarse mesh makes the SSA solve over a
#: near-floating shelf stiff; a line-search Newton rides through it better than
#: the trust-region method used for the (well-conditioned) modern inversion.
PROGNOSTIC_SOLVER_PARAMETERS = {
    "snes_type": "newtonls",
    "snes_max_it": 100,
    "snes_linesearch_type": "bt",
    "ksp_type": "gmres",
    "pc_type": "lu",
    "pc_factor_mat_solver_type": "mumps",
}


def make_solver(config: DomainConfig, mesh, ramp: bool = True, tlm: bool = False):
    r"""Flow solver with the terminus condition, friction and fluidity per solve.

    ``tlm=True`` builds it with the tlm_adjoint-safe diagnostic solver
    (:class:`rossdeglac.tlm_flow.TLMPETScSolver`) so the solve can be taped for
    the Stage 2 time-dependent inversion; the default uses stock icepack.
    """
    from .meshing import boundary_roles

    def friction(**kwargs):
        C = kwargs["friction"]
        if ramp:
            C = C * flotation_ramp(kwargs["thickness"], kwargs["surface"])
        return icepack.models.friction.bed_friction(
            velocity=kwargs["velocity"], friction=C
        )

    model = icepack.models.IceStream(friction=friction, terminus=terminus)
    roles = boundary_roles(config, mesh)
    opts = dict(
        dirichlet_ids=roles["inflow"],
        side_wall_ids=roles["side_wall"],
        diagnostic_solver_parameters=PROGNOSTIC_SOLVER_PARAMETERS,
    )
    if tlm:
        from .tlm_flow import make_flow_solver

        return make_flow_solver(model, **opts)
    return icepack.solvers.FlowSolver(model, diagnostic_solver_type="petsc", **opts)


class TransientStalled(RuntimeError):
    r"""The diagnostic solve failed even at the minimum timestep.

    On a coarse fixed mesh this is what an unresolved grounding-line instability
    looks like: past some retreat the SSA solve over a near-floating shelf stops
    converging regardless of step size. The partial ``history`` up to the
    failure is carried on the exception so the caller can keep it.
    """

    def __init__(self, age: float, step: float, history=None):
        self.age = age
        self.step = step
        self.history = history or []
        super().__init__(
            f"diagnostic solve failed at {age:.0f} yr BP with dt={step:.3g} yr; "
            "the grounding line likely needs a finer mesh or a sub-element "
            "grounding-line parameterization to go further"
        )


def run_forward(
    state: ModelState,
    config: DomainConfig,
    ages,
    downstream_thickness: typing.Callable,
    accumulation: typing.Callable = lambda age: 0.3,
    dt: float = 1.0,
    min_thickness: float = 30.0,
    cfl: float = 0.5,
    min_step: float = 0.03125,
    ramp: bool = True,
    verbose: bool = True,
) -> list:
    r"""Evolve a glacier under a downstream-thickness history.

    Parameters
    ----------
    state
        Initial condition, corresponding to ``ages[0]``. Uses ``state.fluidity``
        if present, else a temperature-based constant.
    ages
        Ages to snapshot, years before present, strictly decreasing.
    downstream_thickness
        ``h_D(age)`` -> downstream thickness at the terminus. May return a scalar
        or a Firedrake field; the terminus only uses its trace on the ice front.
    accumulation
        Surface mass balance ``a(age)`` in meters/year.
    dt, cfl, min_step
        Target step, Courant ceiling (the fast floating tongue forces sub-year
        steps), and the step-halving floor before :class:`TransientStalled`.

    Returns
    -------
    list
        ``(age, ModelState)`` pairs, one per entry in ``ages``.
    """
    ages = np.asarray(ages, dtype=float)
    if np.any(np.diff(ages) >= 0):
        raise ValueError("ages must be strictly decreasing (oldest first)")

    solver = make_solver(config, state.mesh, ramp=ramp)
    Q = state.thickness.function_space()
    A = state.fluidity if state.fluidity is not None else _fluidity(state, config)
    min_cell = _min_cell_size(state.mesh)

    h = state.thickness.copy(deepcopy=True)
    s = state.surface.copy(deepcopy=True)
    u = state.velocity.copy(deepcopy=True)
    C = state.friction
    h_inflow = h.copy(deepcopy=True)

    history = [(float(ages[0]), _snapshot(state, C, A, u, h, s, downstream_thickness(ages[0])))]

    for start, stop in zip(ages[:-1], ages[1:]):
        remaining = start - stop
        while remaining > 1e-9:
            step = min(dt, remaining, cfl * min_cell / _max_speed(u))
            age = stop + remaining
            h_D = _as_field(Q, downstream_thickness(age))
            a = Constant(accumulation(age))
            try:
                h_new = solver.prognostic_solve(
                    step, thickness=h, velocity=u, accumulation=a,
                    thickness_inflow=h_inflow,
                )
                h_new = firedrake.Function(Q).interpolate(
                    firedrake.max_value(h_new, min_thickness)
                )
                s_new = icepack.compute_surface(thickness=h_new, bed=state.bed)
                u_new = solver.diagnostic_solve(
                    velocity=u, thickness=h_new, surface=s_new, fluidity=A,
                    friction=C, thickness_downstream=h_D,
                )
            except firedrake.ConvergenceError:
                if step <= min_step:
                    raise TransientStalled(stop + remaining, step, history) from None
                dt = max(min_step, step / 2)
                if verbose:
                    print(f"[{config.name}] solve failed, dt -> {dt:.3g} yr", flush=True)
                continue
            h, s, u = h_new, s_new, u_new
            remaining -= step
        history.append(
            (float(stop), _snapshot(state, C, A, u, h, s, downstream_thickness(stop)))
        )
        if verbose:
            print(f"[{config.name}] {stop:8.0f} yr BP", flush=True)

    return history


def _fluidity(state, config):
    from .physics import real_constant

    return real_constant(state.mesh, icepack.rate_factor(config.inversion.temperature))


def _as_field(Q, value):
    if isinstance(value, firedrake.Function):
        return value
    return firedrake.Function(Q).interpolate(Constant(value))


def _min_cell_size(mesh) -> float:
    DG0 = firedrake.FunctionSpace(mesh, "DG", 0)
    diameters = firedrake.Function(DG0).interpolate(firedrake.CellDiameter(mesh))
    return float(diameters.dat.data_ro.min())


def _max_speed(u) -> float:
    return max(float(np.sqrt((u.dat.data_ro**2).sum(axis=1)).max()), 1.0)


def _snapshot(state, C, A, u, h, s, h_D) -> ModelState:
    Q = h.function_space()
    return ModelState(
        mesh=state.mesh,
        friction=C,
        fluidity=A if isinstance(A, firedrake.Function) else None,
        velocity=u.copy(deepcopy=True),
        thickness=h.copy(deepcopy=True),
        bed=state.bed,
        surface=s.copy(deepcopy=True),
        thickness_downstream=_as_field(Q, h_D),
    )
