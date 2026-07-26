r"""Stage 2: time-dependent inversion for the downstream surface-elevation history.

Built on the MISMIP time-dependent DA method (``~/projects/mismip_time-dependent-da``),
self-contained here: **tlm_adjoint** with multistage checkpointing over the
deglacial window, the discrete-observation l2 misfit (:mod:`rossdeglac.misfit`),
a temporal-smoothness prior (:mod:`rossdeglac.prior`), and scipy L-BFGS-B with
hard bounds and tlm_adjoint gradients.

The control is the **downstream surface-elevation history** ``s_D(t)`` - one
scalar per control age, uniform across the terminus, piecewise-linear in time.
The terminus downstream thickness follows the local bed,
``h_D(x, y, t) = max(s_D(t) - bed(x, y), h_floor)``, so a uniform downstream
surface gives a bed-varying downstream thickness. Friction and fluidity come
fixed from Stage 1. The grounding-zone flux history is the derived output.

Importing this module activates ``tlm_adjoint.firedrake`` (it patches firedrake
for taping); keep it out of forward-only / Stage-1 (pyadjoint) code paths.
"""

import numpy as np
from scipy.optimize import minimize as scipy_minimize

from tlm_adjoint.firedrake import (
    Functional,
    compute_gradient,
    new_block,
    reset_manager,
    start_manager,
    stop_manager,
    var_scalar_value,
)

import firedrake
from firedrake import Constant

import icepack

from .config import DomainConfig
from .meshing import terminus_ids
from .misfit import add_coeff_misfit, coeff_misfit_val
from .physics import grounding_zone_flux, real_constant
from .prior import temporal_regularization
from .state import ModelState
from .transient import make_solver


def downstream_thickness_field(Q, s_D, bed, h_floor=10.0):
    r"""``h_D = max(s_D - bed, h_floor)`` as a materialized field.

    ``s_D`` is the uniform downstream surface (a Real-space Function or scalar
    expression); the interpolation keeps the adjoint dependence on it.
    """
    return firedrake.Function(Q).interpolate(
        firedrake.max_value(s_D - bed, h_floor)
    )


def schedule_value(control_values, control_ages, age):
    r"""Piecewise-linear ``s_D`` at ``age`` from control values at control ages.

    ``control_values`` are Real-space Functions (result stays differentiable
    w.r.t. them); ``control_ages`` are fixed floats, strictly decreasing.
    """
    if age >= control_ages[0]:
        return control_values[0]
    if age <= control_ages[-1]:
        return control_values[-1]
    for i in range(len(control_ages) - 1):
        a0, a1 = control_ages[i], control_ages[i + 1]  # a0 > a1
        if a1 <= age <= a0:
            w = (age - a1) / (a0 - a1)  # 1 at a0, 0 at a1
            return w * control_values[i] + (1 - w) * control_values[i + 1]
    return control_values[-1]


def _forward(state, config, solver, A, control_values, control_ages, obs_ages,
             dt, min_thickness, accumulation, gamma, magnitude_weight):
    r"""Tape the transient and return the cost Functional J (misfit + prior).

    Drives the terminus with ``h_D = s_D(t) - bed`` and accumulates a surface
    misfit at each observation age against ``state``-carried observations.
    """
    Q = state.thickness.function_space()
    bed = state.bed
    C = state.friction

    h = firedrake.Function(Q, name="h").assign(state.thickness)
    s = firedrake.Function(Q, name="s").assign(state.surface)
    u = firedrake.Function(state.velocity.function_space(), name="u").assign(state.velocity)
    h_inflow = firedrake.Function(Q).assign(state.thickness)

    start, stop = control_ages[0], control_ages[-1]
    n_steps = max(1, int(round((start - stop) / dt)))
    step = (start - stop) / n_steps

    J = Functional(name="J")
    observed = _FORWARD_OBS["surfaces"]
    sigma_s = _FORWARD_OBS["sigma_s"]

    def maybe_observe(age_now):
        for obs_age, s_obs in observed.items():
            if abs(age_now - obs_age) < step / 2 + 1e-9 and obs_age not in _seen:
                ds = firedrake.Function(Q, name=f"ds{len(_seen)}")
                ds.assign(s - s_obs)
                add_coeff_misfit(J, ds, 1.0 / sigma_s**2)
                _seen.add(obs_age)

    _seen = set()
    maybe_observe(start)

    age = start
    for k in range(n_steps):
        new_block()
        age_mid = age - step / 2
        s_D = schedule_value(control_values, control_ages, age_mid)
        h_D = downstream_thickness_field(Q, s_D, bed, h_floor=min_thickness)
        a = Constant(accumulation(age_mid))
        h = solver.prognostic_solve(
            step, thickness=h, velocity=u, accumulation=a, thickness_inflow=h_inflow
        )
        h = firedrake.Function(Q, name=f"h{k}").interpolate(
            firedrake.max_value(h, min_thickness)
        )
        s = icepack.compute_surface(thickness=h, bed=bed)
        u = solver.diagnostic_solve(
            velocity=u, thickness=h, surface=s, fluidity=A, friction=C,
            thickness_downstream=h_D,
        )
        age -= step
        maybe_observe(age)

    J.addto(temporal_regularization(
        control_values, gamma, prior_mean=_FORWARD_OBS["prior_mean"],
        magnitude_weight=magnitude_weight,
    ))
    return J


# Observation payload passed to _forward without threading through the tape.
_FORWARD_OBS = {}


def simulate_surfaces(state, config, s_D_values, control_ages, obs_ages,
                      dt=1.0, min_thickness=10.0, accumulation=lambda age: 0.3):
    r"""Untaped fixed-step forward; return ``{age: surface}`` at ``obs_ages``.

    Uses the SAME stepping and terminus parameterization as the taped inversion
    forward, so a twin generated here has no forward-model mismatch with the
    inversion. ``s_D_values`` are plain floats (the truth), one per control age.
    """
    mesh = state.mesh
    Q = state.thickness.function_space()
    A = state.fluidity if state.fluidity is not None else real_constant(
        mesh, icepack.rate_factor(config.inversion.temperature)
    )
    solver = make_solver(config, mesh, tlm=False)
    values = [real_constant(mesh, v) for v in s_D_values]

    h = state.thickness.copy(deepcopy=True)
    s = state.surface.copy(deepcopy=True)
    u = state.velocity.copy(deepcopy=True)
    h_inflow = state.thickness.copy(deepcopy=True)

    start, stop = control_ages[0], control_ages[-1]
    n_steps = max(1, int(round((start - stop) / dt)))
    step = (start - stop) / n_steps

    obs_ages = sorted(obs_ages, reverse=True)
    surfaces, seen = {}, set()
    if start in obs_ages:
        surfaces[start] = s.copy(deepcopy=True); seen.add(start)

    age = start
    for _ in range(n_steps):
        s_D = schedule_value(values, control_ages, age - step / 2)
        h_D = downstream_thickness_field(Q, s_D, state.bed, h_floor=min_thickness)
        a = Constant(accumulation(age - step / 2))
        h = solver.prognostic_solve(step, thickness=h, velocity=u,
                                    accumulation=a, thickness_inflow=h_inflow)
        h.interpolate(firedrake.max_value(h, min_thickness))
        s = icepack.compute_surface(thickness=h, bed=state.bed)
        u = solver.diagnostic_solve(velocity=u, thickness=h, surface=s,
                                    fluidity=A, friction=state.friction,
                                    thickness_downstream=h_D)
        age -= step
        for obs_age in obs_ages:
            if abs(age - obs_age) < step / 2 + 1e-9 and obs_age not in seen:
                surfaces[obs_age] = s.copy(deepcopy=True); seen.add(obs_age)
    return surfaces


def invert_downstream_history(
    state: ModelState,
    config: DomainConfig,
    observed_surfaces,
    control_ages,
    initial_downstream=None,
    bounds=None,
    dt: float = 1.0,
    min_thickness: float = 10.0,
    accumulation=lambda age: 0.3,
    sigma_s: float = 5.0,
    gamma: float = 1.0,
    magnitude_weight: float = 1e-3,
    max_iterations: int = 30,
    verbose: bool = True,
):
    r"""Infer ``s_D(t)`` so the modelled surface history matches observations.

    Parameters
    ----------
    observed_surfaces
        ``{age: surface Function}`` - the elevation record to match.
    control_ages
        Ages (yr BP, strictly decreasing) at which ``s_D`` is a free control.
    sigma_s
        Surface-elevation observation error, meters.
    gamma
        Temporal-smoothness prior strength on ``s_D(t)``.

    Returns
    -------
    dict with ``s_D`` (age -> inferred value), ``J``, and ``result`` (scipy).
    """
    mesh = state.mesh
    A = state.fluidity if state.fluidity is not None else real_constant(
        mesh, icepack.rate_factor(config.inversion.temperature)
    )
    solver = make_solver(config, mesh, tlm=True)

    if initial_downstream is None:
        initial_downstream = float(_boundary_mean(state.surface, config, mesh))
    control_values = [real_constant(mesh, initial_downstream) for _ in control_ages]

    _FORWARD_OBS.clear()
    _FORWARD_OBS.update(
        surfaces=dict(observed_surfaces),
        sigma_s=sigma_s,
        prior_mean=initial_downstream,
    )

    obs_ages = sorted(observed_surfaces, reverse=True)

    n_steps = max(1, int(round((control_ages[0] - control_ages[-1]) / dt)))

    def objective_and_gradient(x):
        for v, xi in zip(control_values, x):
            v.dat.data[:] = xi
        reset_manager("multistage", {"blocks": n_steps,
                                     "snaps_in_ram": min(n_steps, 30)})
        start_manager()
        J = _forward(state, config, solver, A, control_values, control_ages,
                     obs_ages, dt, min_thickness, accumulation, gamma,
                     magnitude_weight)
        stop_manager()
        Jval = var_scalar_value(J)
        grads = compute_gradient(J, control_values)
        g = np.array([float(gi.dat.data_ro[0]) for gi in grads])
        if verbose:
            print(f"  J = {Jval:.6e}  |g| = {np.linalg.norm(g):.3e}  "
                  f"s_D = {[round(float(v.dat.data_ro[0]), 1) for v in control_values]}",
                  flush=True)
        return Jval, g

    if bounds is None:
        lo, hi = initial_downstream - 800.0, initial_downstream + 400.0
        bounds = [(lo, hi)] * len(control_ages)

    x0 = np.array([initial_downstream] * len(control_ages))
    result = scipy_minimize(
        objective_and_gradient, x0, jac=True, method="L-BFGS-B",
        bounds=bounds, options={"maxiter": max_iterations, "disp": False},
    )
    for v, xi in zip(control_values, result.x):
        v.dat.data[:] = xi

    inferred = {age: float(v.dat.data_ro[0]) for age, v in zip(control_ages, control_values)}
    if verbose:
        print("inferred s_D(t):", {a: round(v, 1) for a, v in inferred.items()}, flush=True)
    return {"s_D": inferred, "J": float(result.fun), "result": result}


def flux_history(history, config: DomainConfig) -> list:
    r"""Grounding-zone flux (m^3/yr) at each snapshot of a forward ``history``."""
    mesh = history[0][1].mesh
    gate = terminus_ids(config, mesh)
    return [
        (age, grounding_zone_flux(snap.thickness, snap.velocity, gate))
        for age, snap in history
    ]


def _boundary_mean(field, config: DomainConfig, mesh) -> float:
    r"""Mean of a field over the terminus boundary."""
    gate = terminus_ids(config, mesh)
    ds = firedrake.ds(tuple(gate))
    one = firedrake.Function(firedrake.FunctionSpace(mesh, "R", 0)).assign(1.0)
    return firedrake.assemble(field * ds) / firedrake.assemble(one * ds)
