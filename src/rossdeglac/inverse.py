r"""Inferring basal friction from surface velocity.

This is the workflow that was copy-pasted across the Amundsen, Beardmore and
Nimrod notebooks, with three corrections:

* ``firedrake.interpolate(expr, Q)`` returns a symbolic ``Interpolate`` object
  in Firedrake 2026, not a ``Function``. Assembling into a function is now
  explicit.
* Dirichlet boundary IDs come from the mesh instead of a hard-coded ``[1..7]``.
* Basal drag can be ramped down towards flotation, so that the grounding line
  is not a discontinuity in the friction field.
"""

import firedrake
from firedrake import Constant, dx, grad, inner, sqrt

import icepack
import icepack.models.friction
import icepack.solvers
import icepack.statistics
from icepack.constants import (
    gravity as g,
    ice_density as ρ_I,
    water_density as ρ_W,
    weertman_sliding_law as m,
)

from .config import DomainConfig
from .meshing import dirichlet_ids
from .observations import Observations
from .state import ModelState

#: PETSc options that converged for every domain tried so far.
DIAGNOSTIC_SOLVER_PARAMETERS = {
    "snes_type": "newtontr",
    "snes_max_it": 200,
    "ksp_type": "gmres",
    "pc_type": "lu",
    "pc_factor_mat_solver_type": "mumps",
}


def real_constant(mesh, value):
    r"""A spatially-constant field that pyadjoint will accept.

    Firedrake 2026 forbids ``firedrake.Constant`` inside a taped computation
    (``block_utils.isconstant`` raises "requires a domain"); the supported
    constant is a function in the ``"R"`` (real) space. icepack's solvers also
    reject bare floats for fields like fluidity, so this is the type to use for
    a scalar parameter that must survive the adjoint.
    """
    R = firedrake.FunctionSpace(mesh, "R", 0)
    return firedrake.Function(R).assign(value)


def flotation_ramp(thickness, surface):
    r"""Effective-pressure factor :math:`\phi = 1 - p_W / p_I`.

    Goes to zero as the ice approaches flotation, so basal drag switches off
    continuously across the grounding line rather than as a shock.
    """
    p_W = ρ_W * g * firedrake.max_value(0, thickness - surface)
    p_I = ρ_I * g * thickness
    return 1 - p_W / p_I


def driving_stress(observations: Observations, smoothing_length: float):
    r"""Smoothed driving stress :math:`\tau_d = -\rho_I g h \nabla s`.

    Solved as a regularized least-squares fit rather than interpolated, because
    the raw gradient of an interpolated surface is noisy.
    """
    V = observations.V
    α = smoothing_length
    τ = firedrake.Function(V)
    τ_d = -ρ_I * g * observations.thickness * grad(observations.surface)
    misfit = 0.5 * inner(τ - τ_d, τ - τ_d) * dx
    smoothness = 0.5 * α**2 * inner(grad(τ), grad(τ)) * dx
    J = misfit + smoothness
    firedrake.solve(firedrake.derivative(J, τ) == 0, τ)
    return τ


def initial_friction(observations: Observations, config: DomainConfig):
    r"""First guess at the sliding coefficient, and its domain average.

    Assumes a fixed fraction of the driving stress is taken up by basal drag,
    then inverts the Weertman law for the coefficient that would produce the
    observed speed.
    """
    settings = config.inversion
    Q = observations.Q
    τ = driving_stress(observations, settings.driving_stress_smoothing)

    u_obs = observations.velocity
    speed = sqrt(inner(u_obs, u_obs))
    expr = settings.friction_fraction * sqrt(inner(τ, τ)) / speed ** (1 / m)
    C = firedrake.Function(Q).interpolate(expr)

    # A plain float, not a firedrake.Constant: in Firedrake 2026 a Constant
    # cannot appear in a pyadjoint-taped computation (it raises "Constant
    # requires a domain"), and C_0 is used inside the taped friction closure.
    C_0 = float(firedrake.assemble(C * dx) / observations.area)
    return C, C_0


def make_flow_solver(config: DomainConfig, observations: Observations, C_0, ramp: bool):
    r"""An ``IceStream`` solver whose friction is parameterized by ``log_friction``."""

    def friction(**kwargs):
        u = kwargs["velocity"]
        θ = kwargs["log_friction"]
        C = C_0 * firedrake.exp(θ)
        if ramp:
            C = C * flotation_ramp(kwargs["thickness"], kwargs["surface"])
        return icepack.models.friction.bed_friction(velocity=u, friction=C)

    model = icepack.models.IceStream(friction=friction)
    opts = {
        "dirichlet_ids": dirichlet_ids(config, observations.mesh),
        "side_wall_ids": list(config.side_wall_ids),
        "diagnostic_solver_type": "petsc",
        "diagnostic_solver_parameters": DIAGNOSTIC_SOLVER_PARAMETERS,
    }
    return icepack.solvers.FlowSolver(model, **opts)


def invert_friction(
    observations: Observations,
    config: DomainConfig,
    ramp: bool = True,
    verbose: bool = True,
):
    r"""Estimate the sliding coefficient that reproduces the observed velocity.

    Returns
    -------
    ModelState
        The inferred friction together with the flow field it produces.
    """
    settings = config.inversion
    Q = observations.Q
    _, C_0 = initial_friction(observations, config)
    solver = make_flow_solver(config, observations, C_0, ramp=ramp)

    # All fixed scalars below are plain Python floats, never firedrake.Constant:
    # they live inside the pyadjoint-taped simulation/loss/regularization, and a
    # taped Constant raises "requires a domain" in Firedrake 2026. UFL promotes
    # floats to literals in the forms without ever taping them.
    A = real_constant(observations.mesh, icepack.rate_factor(settings.temperature))
    h, s, u_obs = observations.thickness, observations.surface, observations.velocity

    def simulation(θ):
        return solver.diagnostic_solve(
            velocity=u_obs, thickness=h, surface=s, fluidity=A, log_friction=θ
        )

    area = observations.area
    σ = settings.velocity_sigma

    def loss_functional(u):
        δu = u - u_obs
        return 0.5 / area * ((δu[0] / σ) ** 2 + (δu[1] / σ) ** 2) * dx

    L = settings.regularization_length

    def regularization(θ):
        return 0.5 * L**2 / area * inner(grad(θ), grad(θ)) * dx

    problem = icepack.statistics.StatisticsProblem(
        simulation=simulation,
        loss_functional=loss_functional,
        regularization=regularization,
        controls=firedrake.Function(Q),
    )
    estimator = icepack.statistics.MaximumProbabilityEstimator(
        problem,
        gradient_tolerance=settings.gradient_tolerance,
        step_tolerance=settings.step_tolerance,
        max_iterations=settings.max_iterations,
    )
    θ = estimator.solve()

    u = simulation(θ)
    C = firedrake.Function(Q).interpolate(C_0 * firedrake.exp(θ))
    if verbose:
        print(f"[{config.name}] rms velocity misfit: {rms_misfit(u, u_obs):.2f} m/yr")

    return ModelState(
        mesh=observations.mesh,
        friction=C,
        velocity=u,
        thickness=h,
        bed=observations.bed,
        surface=s,
    )


def rms_misfit(u, u_obs) -> float:
    r"""Area-weighted RMS velocity misfit, meters/year."""
    mesh = u.function_space().mesh()
    area = firedrake.assemble(Constant(1.0) * dx(mesh))
    δu = u - u_obs
    return float(firedrake.assemble(inner(δu, δu) * dx) / area) ** 0.5
