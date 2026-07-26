r"""Dual/mixed-form SSA forward model (icepack2), robust at zero thickness.

Standard SSA (icepack) is ill-posed as the thickness goes to zero, so a
retreating terminus blows the solver up. icepack2's **dual form** carries the
membrane stress ``M`` and basal stress ``tau`` as explicit unknowns alongside
the velocity ``u`` and stays solvable at ``h = 0`` - so deglaciation resolves
self-consistently on a fixed mesh, no remeshing. Built from the icepack2
``rainier`` (dual momentum) and ``frontal-ablation`` (variational-inequality
mass balance) recipes, keeping the ross-deglaciation problem unchanged: an outlet
glacier with an inflow boundary and a downstream terminus driven by the Stage 2
control ``s_D(t)`` through ``h_D = s_D - bed``.

Friction mapping: our Weertman coefficient ``C`` (``tau_b = C |u|^{1/m-1} u``)
maps to the dual sliding coefficient ``K = C^{-m}`` (``u = -K |tau|^{m-1} tau``);
icepack2's ``flow_law_coefficient`` is just the fluidity ``A``.

Importing this module pulls in icepack2/irksome; it does not import icepack's
pyadjoint statistics, so it composes with ``tlm_adjoint`` for the Stage 2 adjoint.
"""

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

#: Reference stress for the characteristic-scale rheology, MPa.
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
                   h_min=1.0):
    r"""Return ``(F, J_r)`` for the dual momentum balance.

    ``F`` is the residual; ``J_r`` is the Jacobian of a thickness-regularized
    residual (``max(h_min, h)``), which keeps the linear solves well-posed where
    the ice has thinned to nothing.
    """
    n = Constant(glen_flow_law)
    A = fluidity
    K = sliding_coefficient(friction)
    τ_c = Constant(TAU_C)
    rheology = {
        "flow_law_exponent": n,
        "flow_law_coefficient": A,  # ε_c / τ_c^n with ε_c = A τ_c^n
        "sliding_exponent": Constant(m_slide),
        "sliding_coefficient": K,
    }
    fns = [
        model.minimization.viscous_power,
        model.minimization.friction_power,
        model.minimization.momentum_balance,
    ]
    u, M, τ = firedrake.split(z)

    def assemble_L(thickness):
        fields = {
            "velocity": u, "membrane_stress": M, "basal_stress": τ,
            "thickness": thickness, "surface": s,
        }
        L = sum(fn(**fields, **rheology) for fn in fns)
        if h_D is not None:
            roles = boundary_roles(config, mesh)
            L = L + downstream_terminus(u, thickness, h_D, roles["terminus"])
        return L

    F = derivative(assemble_L(h), z)
    F_r = derivative(assemble_L(max_value(Constant(h_min), h)), z)
    J_r = derivative(F_r, z)
    return F, J_r, n


def make_momentum_solver(z, h, s, friction, fluidity, config, mesh, u_inflow=None,
                         h_D=None, h_min=1.0):
    r"""Configured dual momentum solver plus its continuation callable.

    Returns ``(solver, n, solve_with_continuation)``. The flow-law exponent is
    ramped 1 -> 3 to globalize the nonlinear solve, as in the rainier demo. The
    inflow velocity is held Dirichlet on the velocity subspace when given.
    """
    F, J_r, n = momentum_forms(
        z, h, s, friction, fluidity, config, mesh, h_D=h_D, h_min=h_min
    )
    inflow = boundary_roles(config, mesh)["inflow"]
    bcs = None
    if u_inflow is not None and inflow:
        V = z.function_space().sub(0).collapse()
        u_bc = firedrake.Function(V).interpolate(u_inflow)  # match CG1 element
        bcs = firedrake.DirichletBC(z.function_space().sub(0), u_bc, inflow)
    qdegree = max(8, glen_flow_law)
    problem = firedrake.NonlinearVariationalProblem(
        F, z, J=J_r, bcs=bcs,
        form_compiler_parameters={"quadrature_degree": qdegree},
    )
    solver = firedrake.NonlinearVariationalSolver(
        problem, solver_parameters=MOMENTUM_SOLVER_PARAMETERS
    )

    def solve(steps=5):
        for exponent in np.linspace(1.0, glen_flow_law, steps):
            n.assign(exponent)
            solver.solve()

    return solver, n, solve


def solve_momentum(mesh, h, s, friction, fluidity, config, u_init=None,
                   u_inflow=None, h_D=None, h_min=1.0, steps=5):
    r"""Diagnostic dual-form velocity solve. Returns the mixed function ``z``.

    The velocity is ``z.subfunctions[0]``; ``firedrake.split(z)[0]`` inside forms.
    """
    Z = mixed_space(mesh)
    z = firedrake.Function(Z)
    if u_init is not None:
        z.sub(0).interpolate(u_init)  # interpolate across the CG2 -> CG1 element
    _, _, solve = make_momentum_solver(
        z, h, s, friction, fluidity, config, mesh,
        u_inflow=u_inflow, h_D=h_D, h_min=h_min,
    )
    solve(steps=steps)
    return z
