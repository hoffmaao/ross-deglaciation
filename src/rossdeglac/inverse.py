r"""Stage 1: modern snapshot inversion for traction and fluidity.

From modern surface elevation and surface velocity, jointly infer the basal
traction and the ice fluidity consistent with present-day flow. This extends the
reference (danshapero/beardmore ``initialize.ipynb``, friction-only) by inferring
fluidity as a second control.

Traction and fluidity both slow the ice, so they cannot be cleanly separated
from surface velocity on grounded ice. We control that ill-posedness with a
**temperature prior**: log-fluidity is pulled toward zero, i.e. the fluidity
toward ``A_0 = rate_factor(temperature)``, so the inversion only moves it where
the data genuinely demand it (most strongly on floating ice, where there is no
basal drag).

Firedrake 2026 notes carried through: ``firedrake.interpolate(expr, Q)`` returns
a symbolic ``Interpolate`` (assemble into a Function explicitly), and a
``firedrake.Constant`` cannot appear in adjoint-taped code - fixed scalars are
floats and fixed fields are Real-space Functions.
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
    weertman_sliding_law as m,
)

from .config import DomainConfig
from .meshing import boundary_roles
from .observations import Observations
from .physics import flotation_ramp, real_constant, terminus
from .state import ModelState

#: PETSc options for the diagnostic solve inside the inversion.
DIAGNOSTIC_SOLVER_PARAMETERS = {
    "snes_type": "newtontr",
    "snes_max_it": 200,
    "ksp_type": "gmres",
    "pc_type": "lu",
    "pc_factor_mat_solver_type": "mumps",
}


def driving_stress(observations: Observations, smoothing_length: float):
    r"""Smoothed driving stress :math:`\tau_d = -\rho_I g h \nabla s`.

    Fit as a regularized least-squares problem rather than interpolated, because
    the raw gradient of an interpolated surface is noisy.
    """
    V = observations.V
    α = smoothing_length
    τ = firedrake.Function(V)
    τ_d = -ρ_I * g * observations.thickness * grad(observations.surface)
    misfit = 0.5 * inner(τ - τ_d, τ - τ_d) * dx
    smoothness = 0.5 * α**2 * inner(grad(τ), grad(τ)) * dx
    firedrake.solve(firedrake.derivative(misfit + smoothness, τ) == 0, τ)
    return τ


def initial_friction(observations: Observations, config: DomainConfig):
    r"""First guess at the sliding coefficient, and its domain average ``C_0``.

    Assumes a fixed fraction of the driving stress is taken up by basal drag,
    then inverts the Weertman law for the coefficient producing the observed
    speed. The speed is floored so data gaps or stagnant nodes (MEaSUREs zeros)
    cannot send ``C_0`` to infinity.
    """
    settings = config.inversion
    Q = observations.Q
    τ = driving_stress(observations, settings.driving_stress_smoothing)

    speed = sqrt(inner(observations.velocity, observations.velocity))
    u_floor = 1.0  # meters/year
    expr = settings.friction_fraction * sqrt(inner(τ, τ)) / firedrake.max_value(
        speed, u_floor
    ) ** (1 / m)
    C = firedrake.Function(Q).interpolate(expr)

    # Plain float, not a Constant: C_0 is used inside the taped friction closure.
    C_0 = float(firedrake.assemble(C * dx) / observations.area)
    return C, C_0


def make_flow_solver(config: DomainConfig, observations: Observations, C_0, ramp: bool):
    r"""An ``IceStream`` solver with the terminus condition and a log-friction closure."""

    def friction(**kwargs):
        u = kwargs["velocity"]
        θ = kwargs["log_friction"]
        C = C_0 * firedrake.exp(θ)
        if ramp:
            C = C * flotation_ramp(kwargs["thickness"], kwargs["surface"])
        return icepack.models.friction.bed_friction(velocity=u, friction=C)

    model = icepack.models.IceStream(friction=friction, terminus=terminus)
    roles = boundary_roles(config, observations.mesh)
    return icepack.solvers.FlowSolver(
        model,
        dirichlet_ids=roles["inflow"],
        side_wall_ids=roles["side_wall"],
        diagnostic_solver_type="petsc",
        diagnostic_solver_parameters=DIAGNOSTIC_SOLVER_PARAMETERS,
    )


def invert(
    observations: Observations,
    config: DomainConfig,
    ramp: bool = True,
    verbose: bool = True,
) -> ModelState:
    r"""Estimate traction (and, by default, fluidity) from surface velocity.

    Returns a :class:`ModelState` holding the inferred fields together with the
    flow they produce and the modern downstream thickness ``h_D`` used at the
    terminus.
    """
    settings = config.inversion
    Q = observations.Q
    mesh = observations.mesh
    _, C_0 = initial_friction(observations, config)
    solver = make_flow_solver(config, observations, C_0, ramp=ramp)

    h, s, u_obs = observations.thickness, observations.surface, observations.velocity
    # Modern downstream thickness: the observed thickness itself, so the terminus
    # is in balance with today's geometry. Stage 2 perturbs this in time.
    h_D = h

    A_0 = real_constant(mesh, icepack.rate_factor(settings.temperature))
    θ = firedrake.Function(Q)  # log-friction
    φ = firedrake.Function(Q)  # log-fluidity

    def fluidity(control):
        return firedrake.Function(Q).interpolate(A_0 * firedrake.exp(control))

    def simulation(controls):
        θ_c, φ_c = _split(controls)
        A = fluidity(φ_c) if settings.invert_fluidity else A_0
        return solver.diagnostic_solve(
            velocity=u_obs,
            thickness=h,
            surface=s,
            fluidity=A,
            log_friction=θ_c,
            thickness_downstream=h_D,
        )

    area = observations.area
    σ = settings.velocity_sigma

    def loss_functional(u):
        δu = u - u_obs
        return 0.5 / area * ((δu[0] / σ) ** 2 + (δu[1] / σ) ** 2) * dx

    L_θ = settings.regularization_length

    def regularization_theta(controls):
        θ_c, _ = _split(controls)
        return 0.5 * L_θ**2 / area * inner(grad(θ_c), grad(θ_c)) * dx

    L_φ = settings.fluidity_regularization_length
    γ = settings.fluidity_prior_weight

    def regularization_phi(controls):
        _, φ_c = _split(controls)
        # Smoothness plus a temperature prior: the L2 term pulls A -> A_0.
        smoothness = 0.5 * L_φ**2 / area * inner(grad(φ_c), grad(φ_c)) * dx
        prior = 0.5 * γ / area * φ_c**2 * dx
        return smoothness + prior

    if settings.invert_fluidity:
        controls = [θ, φ]
        regularization = [regularization_theta, regularization_phi]
    else:
        controls = [θ]
        regularization = [regularization_theta]

    problem = icepack.statistics.StatisticsProblem(
        simulation=simulation,
        loss_functional=loss_functional,
        regularization=regularization,
        controls=controls,
    )
    # Joint traction+fluidity defaults to BFGS: trust-region Newton takes large
    # steps that overflow the exp() fluidity parameterization on this problem,
    # whereas BFGS's line search stays in a stable region. Friction-only is
    # well-conditioned enough for trust-region.
    algorithm = settings.algorithm or (
        "bfgs" if settings.invert_fluidity else "trust-region"
    )
    estimator = icepack.statistics.MaximumProbabilityEstimator(
        problem,
        algorithm=algorithm,
        gradient_tolerance=settings.gradient_tolerance,
        step_tolerance=settings.step_tolerance,
        max_iterations=settings.max_iterations,
    )
    result = estimator.solve()

    θ_hat, φ_hat = _split(result)
    A = fluidity(φ_hat) if settings.invert_fluidity else A_0
    u = simulation(result)
    C = firedrake.Function(Q).interpolate(C_0 * firedrake.exp(θ_hat))
    if verbose:
        print(f"[{config.name}] rms velocity misfit: {rms_misfit(u, u_obs):.2f} m/yr")

    return ModelState(
        mesh=mesh,
        friction=C,
        fluidity=A if isinstance(A, firedrake.Function) else fluidity(φ_hat),
        velocity=u,
        thickness=h,
        bed=observations.bed,
        surface=s,
        thickness_downstream=firedrake.Function(Q).interpolate(h_D),
    )


def _split(controls):
    r"""Return ``(θ, φ)`` from a controls list, tolerating the friction-only case."""
    if isinstance(controls, (list, tuple)):
        if len(controls) == 1:
            return controls[0], None
        return controls[0], controls[1]
    return controls, None


def rms_misfit(u, u_obs) -> float:
    r"""Area-weighted RMS velocity misfit, meters/year."""
    mesh = u.function_space().mesh()
    area = firedrake.assemble(Constant(1.0) * dx(mesh))
    δu = u - u_obs
    return float(firedrake.assemble(inner(δu, δu) * dx) / area) ** 0.5
