r"""Prognostic runs: evolving a glacier under a forcing history.

A "history" throughout this package is a list of ``(age, ModelState)`` pairs
with ages in years before present, oldest first. That is the object the paleo
constraint operators in :mod:`rossdeglac.constraints` consume.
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
from .inverse import flotation_ramp
from .state import ModelState

#: Prognostic runs retreat the grounding line onto a retrograde bed, where the
#: membrane operator over a thinning shelf gets stiff. A line-search Newton
#: rides through that regime; the trust-region method used for the inversion
#: collapses (``DIVERGED_TR_DELTA``) once the shelf approaches flotation.
PROGNOSTIC_SOLVER_PARAMETERS = {
    "snes_type": "newtonls",
    "snes_max_it": 100,
    "snes_linesearch_type": "bt",
    "ksp_type": "gmres",
    "pc_type": "lu",
    "pc_factor_mat_solver_type": "mumps",
}


@dataclasses.dataclass
class Forcing:
    r"""Time-dependent boundary conditions, as callables of age (years BP).

    Defaults are steady: no change from the initial state.
    """

    #: Surface mass balance, meters/year. Called as ``accumulation(age)``.
    accumulation: typing.Callable = lambda age: 0.3
    #: Sub-shelf melt rate, meters/year, applied where the ice is afloat.
    melt: typing.Callable = lambda age: 0.0

    def at(self, age: float) -> dict:
        return {"accumulation": self.accumulation(age), "melt": self.melt(age)}


def make_solver(config: DomainConfig, mesh, ramp: bool = True):
    r"""Flow solver for prognostic runs, with friction supplied per solve."""

    def friction(**kwargs):
        C = kwargs["friction"]
        if ramp:
            C = C * flotation_ramp(kwargs["thickness"], kwargs["surface"])
        return icepack.models.friction.bed_friction(
            velocity=kwargs["velocity"], friction=C
        )

    from .meshing import dirichlet_ids

    model = icepack.models.IceStream(friction=friction)
    return icepack.solvers.FlowSolver(
        model,
        dirichlet_ids=dirichlet_ids(config, mesh),
        side_wall_ids=list(config.side_wall_ids),
        diagnostic_solver_type="petsc",
        diagnostic_solver_parameters=PROGNOSTIC_SOLVER_PARAMETERS,
    )


def run_transient(
    state: ModelState,
    config: DomainConfig,
    ages: np.ndarray,
    forcing: typing.Optional[Forcing] = None,
    dt: float = 1.0,
    min_thickness: float = 30.0,
    cfl: float = 0.5,
    min_step: float = 0.03125,
    ramp: bool = True,
    verbose: bool = True,
) -> list:
    r"""Evolve a glacier and snapshot it at the requested ages.

    Parameters
    ----------
    state
        Initial condition, corresponding to ``ages[0]``.
    ages
        Ages to record, years before present, decreasing (oldest first).
    dt
        Target timestep in years. Automatically shortened when the CFL
        condition below requires it, never lengthened.
    min_thickness
        Floor on ice thickness, meters. A floor near zero leaves the shelf so
        thin that the diagnostic solve stops converging.
    cfl
        Courant number ceiling. The thickness update is explicit, so a fast
        floating tongue (these outlets reach several km/yr) forces a step
        shorter than the element-crossing time; without this the diagnostic
        solve diverges within a few steps. Lower is safer and slower.
    min_step
        Smallest timestep, in years, that step-halving will fall back to before
        giving up. A failed solve halves ``dt`` and retries; at this floor it
        raises :class:`TransientStalled` instead.

    Returns
    -------
    list
        ``(age, ModelState)`` pairs, one per entry in ``ages``.
    """
    forcing = forcing or Forcing()
    ages = np.asarray(ages, dtype=float)
    if np.any(np.diff(ages) >= 0):
        raise ValueError("ages must be strictly decreasing (oldest first)")

    solver = make_solver(config, state.mesh, ramp=ramp)
    Q = state.thickness.function_space()
    A = icepack.rate_factor(Constant(config.inversion.temperature))
    min_cell = _min_cell_size(state.mesh)

    h = state.thickness.copy(deepcopy=True)
    s = state.surface.copy(deepcopy=True)
    u = state.velocity.copy(deepcopy=True)
    C = state.friction
    h_inflow = h.copy(deepcopy=True)

    history = [(float(ages[0]), _snapshot(state.mesh, C, u, h, state.bed, s))]

    for start, stop in zip(ages[:-1], ages[1:]):
        remaining = start - stop
        while remaining > 1e-9:
            step = min(dt, remaining, cfl * min_cell / _max_speed(u))
            age = start - (start - stop - remaining)
            try:
                h, s, u = _advance(
                    solver, Q, state.bed, forcing, age, step, h, s, u,
                    h_inflow, A, C, min_thickness,
                )
            except firedrake.ConvergenceError:
                if step <= min_step:
                    raise TransientStalled(stop + remaining, step) from None
                dt = max(min_step, step / 2)
                if verbose:
                    print(f"[{config.name}] solve failed, dt -> {dt:.3g} yr", flush=True)
                continue
            remaining -= step
        history.append((float(stop), _snapshot(state.mesh, C, u, h, state.bed, s)))
        if verbose:
            print(f"[{config.name}] {stop:8.0f} yr BP", flush=True)

    return history


class TransientStalled(RuntimeError):
    r"""The diagnostic solve failed even at the minimum timestep.

    On a coarse fixed mesh this is what an unresolved grounding-line
    instability looks like: past some retreat the SSA solve over a near-floating
    shelf stops converging regardless of step size. The age reached is carried
    on the exception so the caller can keep the history up to that point.
    """

    def __init__(self, age: float, step: float):
        self.age = age
        self.step = step
        super().__init__(
            f"diagnostic solve failed at {age:.0f} yr BP with dt={step:.3g} yr; "
            "the grounding line likely needs a finer mesh or a sub-element "
            "grounding-line parameterization to go further"
        )


def _advance(solver, Q, bed, forcing, age, step, h, s, u, h_inflow, A, C, min_thickness):
    r"""One timestep: thickness update, surface, then velocity."""
    a = net_mass_balance(Q, h, s, bed, forcing, age)
    h = solver.prognostic_solve(
        step, thickness=h, velocity=u, accumulation=a, thickness_inflow=h_inflow
    )
    h = firedrake.Function(Q).interpolate(firedrake.max_value(h, min_thickness))
    s = icepack.compute_surface(thickness=h, bed=bed)
    u = solver.diagnostic_solve(
        velocity=u, thickness=h, surface=s, fluidity=A, friction=C
    )
    return h, s, u


def _min_cell_size(mesh) -> float:
    r"""Smallest element-crossing length in the mesh, meters."""
    DG0 = firedrake.FunctionSpace(mesh, "DG", 0)
    diameters = firedrake.Function(DG0).interpolate(firedrake.CellDiameter(mesh))
    return float(diameters.dat.data_ro.min())


def _max_speed(u) -> float:
    return max(float(np.sqrt((u.dat.data_ro**2).sum(axis=1)).max()), 1.0)


def net_mass_balance(Q, thickness, surface, bed, forcing: Forcing, age: float):
    r"""Surface accumulation minus sub-shelf melt where the ice is afloat.

    Melt is what drives grounding-line retreat in these experiments, so it has
    to be applied only seaward of the grounding line - a uniform melt rate would
    thin the grounded ice too.
    """
    from .constraints import height_above_flotation

    accumulation = Constant(forcing.accumulation(age))
    melt = Constant(forcing.melt(age))
    afloat = firedrake.conditional(height_above_flotation(thickness, bed) > 0, 0.0, 1.0)
    return firedrake.Function(Q).interpolate(accumulation - melt * afloat)


def _snapshot(mesh, C, u, h, bed, s) -> ModelState:
    return ModelState(
        mesh=mesh,
        friction=C,
        velocity=u.copy(deepcopy=True),
        thickness=h.copy(deepcopy=True),
        bed=bed,
        surface=s.copy(deepcopy=True),
    )
