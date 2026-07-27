r"""Dual/mixed-form SSA forward model (icepack2), robust at zero thickness.

Standard SSA (icepack) is ill-posed as the thickness goes to zero, so a
retreating terminus blows the solver up. icepack2's **dual form** carries the
membrane stress ``M`` and basal stress ``tau`` as explicit unknowns alongside
the velocity ``u`` and stays solvable at ``h = 0`` - so deglaciation resolves
self-consistently on a fixed mesh, no remeshing. The momentum solve follows the
icepack2 MISMIP recipe (``test/mismip_test.py``: linear regularization, fixed
reference thickness, joint exponent ramp - see :func:`momentum_forms`); the
planned mass balance follows the ``frontal-ablation`` (variational-inequality)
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
    derivative,
    ds,
    inner,
    max_value,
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

#: Reference stress for the characteristic-scale rheology, MPa. Reserved for
#: the dual-native friction parameterization ``K = u_c / tau_c^m`` (the planned
#: rainier-scale ``K ~ 1e5`` synthetic truth).
TAU_C = 0.1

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
                   h_min=1.0, alpha=1e-4, H_ref=None):
    r"""Return ``(F, J_r, (n, m))`` for the regularized dual momentum balance.

    Follows the icepack2 MISMIP recipe, which is far more robust than the bare
    minimization form once boundary conditions are imposed:

    * a **linear (n=m=1) regularization** term scaled by ``alpha`` is added to
      the cubic constitutive relations, so the degenerate zero-strain-rate /
      zero-stress Jacobian stays invertible;
    * the constitutive (viscous / friction) power uses a **fixed reference
      thickness** ``H_ref`` instead of the evolving ``h``, decoupling the
      rheology conditioning from thin ice - only the momentum-balance constraint
      sees the true ``h``.

    ``n`` and ``m`` are returned so the caller can ramp them 1 -> 3 together.
    """
    n = Constant(glen_flow_law)
    m = Constant(m_slide)
    A = fluidity
    K = sliding_coefficient(friction)
    if H_ref is None:
        H_ref = float(firedrake.assemble(h * firedrake.dx) /
                      firedrake.assemble(Constant(1.0) * firedrake.dx(mesh)))
    H = Constant(H_ref)
    α = Constant(alpha)

    u, M, τ = firedrake.split(z)
    viscous = model.minimization.viscous_power
    friction_p = model.minimization.friction_power
    balance = model.minimization.momentum_balance

    def rheo(nn, mm):
        return {"flow_law_exponent": nn, "flow_law_coefficient": A,
                "sliding_exponent": mm, "sliding_coefficient": K}

    def assemble_L(thickness):
        # Constitutive power on the FIXED reference thickness H; the nonlinear
        # (n,m) term plus an alpha-weighted linear (1,1) regulariser.
        rf = {"velocity": u, "membrane_stress": M, "basal_stress": τ,
              "thickness": H, "surface": s}
        L = viscous(**rf, **rheo(n, m)) + friction_p(**rf, **rheo(n, m))
        L = L + α * (viscous(**rf, **rheo(Constant(1), Constant(1)))
                     + friction_p(**rf, **rheo(Constant(1), Constant(1))))
        # Momentum-balance constraint on the TRUE thickness.
        bf = {"velocity": u, "membrane_stress": M, "basal_stress": τ,
              "thickness": thickness, "surface": s}
        L = L + balance(**bf, **rheo(n, m))
        if h_D is not None:
            roles = boundary_roles(config, mesh)
            L = L + downstream_terminus(u, thickness, h_D, roles["terminus"])
        return L

    F = derivative(assemble_L(h), z)
    F_r = derivative(assemble_L(max_value(Constant(h_min), h)), z)
    J_r = derivative(F_r, z)
    return F, J_r, (n, m)


def make_momentum_solver(z, h, s, friction, fluidity, config, mesh, u_inflow=None,
                         h_D=None, h_min=1.0, alpha=1e-4, H_ref=None,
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
    F, J_r, (n, m) = momentum_forms(
        z, h, s, friction, fluidity, config, mesh, h_D=h_D, h_min=h_min,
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
        F, z, J=J_r, bcs=bcs,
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
                   u_inflow=None, h_D=None, h_min=1.0, alpha=1e-4, H_ref=None,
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
        u_inflow=u_inflow, h_D=h_D, h_min=h_min, alpha=alpha, H_ref=H_ref,
        use_bcs=use_bcs,
    )
    solve(steps=steps)
    return z
