r"""Dual/mixed-form SSA forward model (icepack2), robust at zero thickness.

Standard SSA (icepack) is ill-posed as the thickness goes to zero, so a
retreating terminus blows the solver up. icepack2's **dual form** carries the
membrane stress ``M`` and basal stress ``tau`` as explicit unknowns alongside
the velocity ``u`` and stays solvable at ``h = 0`` - so deglaciation resolves
self-consistently on a fixed mesh, no remeshing. The momentum solve uses the
**composite flow law** (icepack2 ``composite_rheology_test`` / ismip7
``COMPOSITE_RHEOLOGY.md``): a Glen (n) term plus a linear (n=1) regulariser on a
fixed reference thickness keeps the Jacobian invertible where the ice thins to
zero at the laterally-confining margins and terminus (see :func:`momentum_forms`).
The planned mass balance follows the ``frontal-ablation`` (variational-inequality)
recipe. The ross-deglaciation problem is unchanged: an outlet
glacier with an inflow boundary and a downstream terminus driven by the Stage 2
control ``s_D(t)`` through ``h_D = s_D - bed``.

Friction mapping: our Weertman coefficient ``C`` (``tau_b = C |u|^{1/m-1} u``)
maps to the dual sliding coefficient ``K = C^{-m}`` (``u = -K |tau|^{m-1} tau``);
icepack2's ``flow_law_coefficient`` is just the fluidity ``A``.

Importing this module pulls in icepack2/irksome; it does not import icepack's
pyadjoint statistics, so it composes with ``tlm_adjoint`` for the Stage 2 adjoint.
"""

import warnings

import numpy as np

import ufl

import firedrake
from firedrake import (
    Constant,
    FacetNormal,
    conditional,
    derivative,
    ds,
    dx,
    eq,
    inner,
    max_value,
    tr,
)

import irksome

from icepack2 import model
from icepack2.constants import (
    glen_flow_law,
    gravity as g,
    ice_density as ρ_I,
    water_density as ρ_W,
    weertman_sliding_law as m_slide,
)

from .config import DomainConfig
from .meshing import boundary_roles

#: Reference stress of the composite flow law, MPa. Sets the scale of the
#: linear branch's coefficients ``A_lin = A*tau_c^(n-1)``, ``K_lin = K*tau_c^(m-1)``
#: (see :func:`momentum_forms`). Also the scale for the dual-native friction
#: parameterization ``K = u_c / tau_c^m``.
TAU_C = 0.1

#: Weight of the composite flow law's linear branch relative to the Glen branch.
ALPHA = 1e-2

#: Fixed reference thickness carrying the linear viscous regulariser, m.
H_REF = 100.0

#: Membrane-stress floor of the Glen viscous branch, MPa. See
#: :func:`glen_viscous_power`; ``1e-6`` of the reference stress ``TAU_C``.
M_EPS = 1e-7

MOMENTUM_SOLVER_PARAMETERS = {
    "snes_type": "newtonls",
    "snes_max_it": 200,
    "snes_linesearch_type": "nleqerr",
    "ksp_type": "gmres",
    "pc_type": "lu",
    "pc_factor_mat_solver_type": "mumps",
}


def mixed_space(mesh):
    r"""The dual-form mixed space ``Z = V x Sigma x T`` for ``(u, M, tau)``."""
    cg1 = firedrake.FiniteElement("CG", mesh.ufl_cell(), 1)
    dg0 = firedrake.FiniteElement("DG", mesh.ufl_cell(), 0)
    V = firedrake.VectorFunctionSpace(mesh, cg1)
    Σ = firedrake.TensorFunctionSpace(mesh, dg0, symmetry=True)
    T = firedrake.VectorFunctionSpace(mesh, cg1)
    return V * Σ * T


def sliding_coefficient(friction):
    r"""Dual sliding coefficient ``K = C^{-m}`` from the Weertman coefficient ``C``."""
    return friction ** (-m_slide)


def glen_viscous_power(M, thickness, fluidity, exponent, mesh, eps=M_EPS):
    r"""icepack2's ``viscous_power`` with the Glen branch's stress floored.

    Identical to ``icepack2.model.minimization.viscous_power`` except that the
    effective stress ``M_2`` entering the ``n != 1`` power is offset by
    ``eps**2``. The offset is what keeps the momentum Jacobian finite where the
    membrane stress is *exactly* zero, which happens in any cell that is
    entirely ice-free: there the momentum balance's driving term ``h eps(u)``
    vanishes identically, so M-stationarity reduces to
    ``alpha H_ref A_lin P(M) = 0`` and the DG0 membrane stress is exactly ``0``.

    The Glen viscous Hessian carries ``M_2**((n - 3) / 2) dM_2 (x) dM_2``. Its
    analytic limit at ``M = 0`` is finite (zero, for ``n > 1``), but in floating
    point it evaluates as ``inf * 0 * 0 = NaN`` at every non-integer exponent of
    the 1 -> 3 continuation ramp, so the factorization fails. Note this is a
    property of the *stress* power alone - no floor on the thickness in front of
    it can repair it, because ``h * NaN`` is still ``NaN``.

    ``eps`` is 1e-6 of the reference stress ``TAU_C``, so the perturbation to
    the constitutive relation at any resolvable stress is ~1e-12 relative.
    """
    d = mesh.geometric_dimension          # FD2026: attribute; FD<=2025: method
    d = d() if callable(d) else d
    M_2 = (inner(M, M) - tr(M) ** 2 / (d + 1)) / 2
    M_n = conditional(
        eq(exponent, 1), M_2, (M_2 + Constant(eps**2)) ** ((exponent + 1) / 2)
    )
    return 2 * thickness * fluidity / (exponent + 1) * M_n * dx


def downstream_terminus(u, h, h_D, terminus_ids):
    r"""Terminus power term for a prescribed downstream thickness ``h_D``.

    The dual-form analogue of the ross-deglaciation SSA terminus condition: the
    net of the local ice overburden and the downstream overburden
    ``0.5 rho_I g (h^2 - h_D^2)`` acting through the outflow. Balanced when
    ``h_D = h``; lowering ``h_D`` drives outflow and retreat.
    """
    mesh = ufl.domain.extract_unique_domain(u)
    ν = FacetNormal(mesh)
    f_I = 0.5 * ρ_I * g * h**2
    f_D = 0.5 * ρ_I * g * h_D**2
    return (f_I - f_D) * inner(u, ν) * ds(tuple(terminus_ids))


def momentum_forms(z, h, s, friction, fluidity, config, mesh, h_D=None,
                   alpha=ALPHA, H_ref=H_REF):
    r"""Return ``(F, J, (n, m))`` for the composite-rheology dual momentum balance.

    Composite flow law (icepack2 ``composite_rheology_test`` /
    ismip7 ``COMPOSITE_RHEOLOGY.md``): the action sums a Glen (n) term and a
    linear (n=1) term for both viscous and friction dissipation. This is what
    keeps the SSA Jacobian invertible as the ice thins to nothing at the
    laterally-confining margins and the terminus:

    * the **Glen** viscous term uses the **true thickness** ``h``, so it
      correctly vanishes as ``h -> 0`` (no viscous resistance in absent ice);
    * the **linear** viscous regulariser uses a small **fixed reference
      thickness** ``H_ref`` (100 m), so it does NOT vanish - a positive-definite
      quadratic in ``M`` that holds the Jacobian up where ``h = 0``;
    * both linear terms take physically-scaled coefficients
      ``A_lin = A*tau_c^(n-1)``, ``K_lin = K*tau_c^(m-1)`` so the linear and
      nonlinear branches agree at the reference stress ``tau_c``, up to ``alpha``.

    Because the two viscous branches carry different thicknesses, the linear
    regulariser's weight relative to Glen is effectively ``alpha*H_ref/h``, not
    ``alpha``: stationarity in ``M`` gives
    ``eps(u) = A*M_2^((n-1)/2)*P(M) + (alpha*H_ref/h)*A_lin*P(M)``. The
    regulariser is therefore negligible in thick ice, comparable to Glen where
    ``h ~ alpha*H_ref``, and dominant as ``h -> 0`` - it softens the effective
    rheology in ice thinner than ``H_ref``, which is exactly the mechanism that
    holds the Jacobian up at the margins and the terminus.

    The thickness entering the Glen viscous term is floored at zero so that its
    Hessian contribution stays positive-semidefinite for a thickness of any
    sign; a transient mass balance without a variational-inequality bound can
    undershoot to small negative ``h``, and the term is identical for ``h >= 0``.
    Its effective stress is floored at :data:`M_EPS` (see
    :func:`glen_viscous_power`), without which the Jacobian is ``NaN`` in cells
    that are entirely ice-free - where ``M`` is exactly zero, because the
    momentum balance's driving term ``h eps(u)`` vanishes identically.

    ``n`` and ``m`` are returned so the caller can ramp them 1 -> 3 together.
    """
    n = Constant(glen_flow_law)
    m = Constant(m_slide)
    A = fluidity
    K = sliding_coefficient(friction)
    τ_c = Constant(TAU_C)
    A_lin = A * τ_c ** (glen_flow_law - 1)
    K_lin = K * τ_c ** (m_slide - 1)
    H = Constant(H_ref)
    α = Constant(alpha)

    u, M, τ = firedrake.split(z)
    viscous = model.minimization.viscous_power
    friction_p = model.minimization.friction_power
    balance = model.minimization.momentum_balance

    fields = {"velocity": u, "membrane_stress": M, "basal_stress": τ, "surface": s}

    # Glen (nonlinear) branch: the viscous term carries the TRUE thickness (so it
    # vanishes as h -> 0), floored at zero to keep its Hessian positive
    # semidefinite. Its effective stress is floored at M_EPS so the Hessian stays
    # finite in cells that are entirely ice-free, where M is exactly zero (see
    # `glen_viscous_power`). friction_power is K/(m+1)*|tau|^(m+1) -
    # thickness-free, so only the viscous term is thickness-weighted. Masking
    # basal traction under floating or absent ice (momentum_balance's `floating`
    # kwarg) is planned with the transient / grounding-line treatment.
    h_visc = max_value(Constant(0.0), h)
    L = (
        glen_viscous_power(M, h_visc, A, n, mesh)
        + friction_p(**fields, sliding_exponent=m, sliding_coefficient=K)
    )
    # Linear regulariser: viscous on the FIXED H_ref, friction thickness-free.
    L = L + α * (
        viscous(**fields, thickness=H, flow_law_exponent=Constant(1),
                flow_law_coefficient=A_lin)
        + friction_p(**fields, sliding_exponent=Constant(1),
                     sliding_coefficient=K_lin)
    )
    # Momentum-balance constraint on the TRUE (unfloored) thickness: it is
    # linear in h, so there is no definiteness issue to guard against.
    L = L + balance(**fields, thickness=h)
    if h_D is not None:
        roles = boundary_roles(config, mesh)
        L = L + downstream_terminus(u, h, h_D, roles["terminus"])

    F = derivative(L, z)
    J = derivative(F, z)
    return F, J, (n, m)


def make_momentum_solver(z, h, s, friction, fluidity, config, mesh, u_inflow=None,
                         h_D=None, alpha=ALPHA, H_ref=H_REF,
                         use_bcs=False):
    r"""Configured dual momentum solver plus its continuation callable.

    Returns ``(solver, (n, m), solve_with_continuation)``. The flow-law and
    sliding exponents are ramped 1 -> 3 together to globalize the nonlinear
    solve, as in the icepack2 MISMIP setup.

    **Boundary conditions.** By default no Dirichlet velocity BC is imposed:
    basal friction anchors the velocity field, so the momentum balance is
    well-posed without one (there is no rigid-translation null space over
    grounded ice), and - crucially - this is the only form tlm_adjoint can tape.
    A Dirichlet BC on any subspace of the mixed function makes tlm_adjoint's
    patched solver raise "incompatible FunctionSpace", so ``use_bcs=True``
    (inflow velocity + free-slip side walls) is available only for non-taped
    forward experiments. Inflow is otherwise carried by the mass balance's
    ``thickness_inflow``.
    """
    F, J, (n, m) = momentum_forms(
        z, h, s, friction, fluidity, config, mesh, h_D=h_D,
        alpha=alpha, H_ref=H_ref,
    )
    bcs = None
    if not use_bcs and u_inflow is not None:
        warnings.warn(
            "u_inflow is ignored because use_bcs=False: the momentum solve is "
            "BC-free (friction-anchored, taping-safe). Pass use_bcs=True to "
            "impose the inflow Dirichlet BC in non-taped forward experiments.",
            stacklevel=2,
        )
    if use_bcs:
        roles = boundary_roles(config, mesh)
        inflow, side_walls = roles["inflow"], roles["side_wall"]
        bcs = []
        if u_inflow is not None and inflow:
            if isinstance(u_inflow, firedrake.Function):
                V = z.function_space().sub(0).collapse()
                u_inflow = firedrake.Function(V).interpolate(u_inflow)
            bcs.append(firedrake.DirichletBC(z.function_space().sub(0), u_inflow, inflow))
        if side_walls:
            bcs.append(
                firedrake.DirichletBC(z.function_space().sub(0).sub(1), 0, side_walls)
            )
        bcs = bcs or None
    qdegree = max(8, glen_flow_law)
    problem = firedrake.NonlinearVariationalProblem(
        F, z, J=J, bcs=bcs,
        form_compiler_parameters={"quadrature_degree": qdegree},
    )
    solver = firedrake.NonlinearVariationalSolver(
        problem, solver_parameters=MOMENTUM_SOLVER_PARAMETERS
    )

    def solve(steps=5):
        if steps < 1:
            raise ValueError(f"steps must be >= 1, got {steps}")
        ramp = np.linspace(0.0, 1.0, steps) if steps >= 2 else np.array([1.0])
        for r in ramp:
            n.assign((1 - r) + r * glen_flow_law)
            m.assign((1 - r) + r * m_slide)
            solver.solve()

    return solver, (n, m), solve


def solve_momentum(mesh, h, s, friction, fluidity, config, u_init=None,
                   u_inflow=None, h_D=None, alpha=ALPHA, H_ref=H_REF,
                   steps=5, use_bcs=False):
    r"""Diagnostic dual-form velocity solve. Returns the mixed function ``z``.

    The velocity is ``z.subfunctions[0]``; ``firedrake.split(z)[0]`` inside forms.
    BC-free by default (friction-anchored, taping-safe); see
    :func:`make_momentum_solver` for ``use_bcs``.
    """
    Z = mixed_space(mesh)
    z = firedrake.Function(Z)
    if u_init is not None:
        # Set the initial guess via raw DOF data, not interpolate-into-alias:
        # z.sub(0) is an alias of the mixed function and tlm_adjoint rejects
        # interpolating into it ("Solution cannot be an alias"). The initial
        # guess carries no control dependence, so a plain data copy is correct.
        V = Z.sub(0).collapse()
        u_cg1 = firedrake.Function(V).interpolate(u_init)
        z.subfunctions[0].dat.data[:] = u_cg1.dat.data_ro
    _, _, solve = make_momentum_solver(
        z, h, s, friction, fluidity, config, mesh,
        u_inflow=u_inflow, h_D=h_D, alpha=alpha, H_ref=H_ref,
        use_bcs=use_bcs,
    )
    solve(steps=steps)
    return z
