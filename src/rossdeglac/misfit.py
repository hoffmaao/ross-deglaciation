r"""Discrete-observation (l2 coefficient-sum) likelihood.

Vendored from the MISMIP time-dependent DA pipeline
(``~/projects/mismip_time-dependent-da/misfit.py``) so this package is
self-contained. One definition of the misfit convention, shared by the taped
objective (``add_coeff_misfit``, on the tlm_adjoint tape) and the untaped
reporting evaluation (``coeff_misfit_val``, numpy on the DOF vectors), so a
reported misfit and the Hessian that is eigendecomposed cannot drift into
different units.

Every degree of freedom is one observation with error ``sigma``, consistent with
the per-DOF white noise the synthetic observations are generated with
(``obs_i = truth_i + sigma * xi_i``).

The tlm_adjoint imports here are CORE-only (not the ``.firedrake`` backend), so
importing this module carries no firedrake/icepack import-order constraint.
"""

import numpy as np

from tlm_adjoint import Float
from tlm_adjoint.equations import InnerProduct
from tlm_adjoint.linear_equation import Matrix
from tlm_adjoint.interface import (
    var_assign,
    var_new_conjugate_dual,
    no_space_type_checking,
)


def coeff_misfit_val(model_fn, obs_fn, sigma):
    r"""``0.5/sigma^2 * sum_i (model - obs)_i^2`` on the DOF vectors (untaped).

    For a vector Function the sum runs over both components. Reporting only.
    """
    d = model_fn.dat.data_ro - obs_fn.dat.data_ro
    return 0.5 / float(sigma) ** 2 * float(np.sum(d * d))


class IdentityMatrix(Matrix):
    r"""The l2 (identity) Riesz map from the primal DOF vector to its conjugate dual.

    With ``InnerProduct(J, x, x, M=IdentityMatrix())`` this yields the plain
    coefficient sum ``sum_i x_i^2`` operating on the primal ``x`` directly - the
    consistent discrete-observation likelihood for per-DOF white noise.
    """

    def __init__(self):
        super().__init__(nl_deps=[], ic=False, adj_ic=False)

    @no_space_type_checking
    def forward_action(self, nl_deps, x, b, *, method="assign"):
        if method != "assign":
            raise ValueError(f"Unexpected method '{method}'")
        var_assign(b, x)

    @no_space_type_checking
    def adjoint_action(self, nl_deps, adj_x, b, b_index=0, *, method="assign"):
        if b_index != 0 or method != "assign":
            raise ValueError("Unexpected b_index/method")
        var_assign(b, adj_x)

    @no_space_type_checking
    def forward_solve(self, x, nl_deps, b):
        var_assign(x, b)

    @no_space_type_checking
    def adjoint_solve(self, adj_x, nl_deps, b):
        assert adj_x is None
        adj_x = var_new_conjugate_dual(b)
        var_assign(adj_x, b)
        return adj_x

    def tangent_linear_rhs(self, tlm_map, x):
        return None


_IDMAT = IdentityMatrix()


def add_coeff_misfit(J, residual, inv_var):
    r"""Add ``0.5 * inv_var * sum_i residual_i^2`` to the Functional ``J``.

    ``residual = model - obs`` must be a materialized Function (not a UFL expr).
    """
    term = Float(name="misfit_term")
    InnerProduct(term, residual, residual, M=_IDMAT, alpha=0.5 * inv_var).solve()
    J.addto(term)
