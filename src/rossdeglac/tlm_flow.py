r"""tlm_adjoint-compatible flow solver, scoped to this project.

Stock icepack's ``PETScSolver`` builds its Dirichlet boundary condition with the
solution field itself as the BC value::

    bcs = firedrake.DirichletBC(V, u, self._dirichlet_ids)   # u is the solution

tlm_adjoint cannot tape that - it rejects a boundary condition whose value *is*
the solution variable (``unpack_bcs`` raises ``ValueError: Invalid dependency``).
The MISMIP pipeline solved this by patching icepack in place; here we keep the
shared icepack install untouched and instead subclass the solver locally, giving
the BC its own Function ``_bc_val`` that is kept in sync with the prescribed
inflow velocity.

Use :func:`make_flow_solver` (or pass ``diagnostic_solver_type=TLMPETScSolver``
to ``icepack.solvers.FlowSolver``) for any solve that must be differentiated
through with tlm_adjoint.
"""

import firedrake

import icepack.solvers
from icepack.solvers.flow_solver import PETScSolver


class TLMPETScSolver(PETScSolver):
    r"""``PETScSolver`` whose Dirichlet BC value is a separate, taped-safe field.

    Behaviour is identical to the stock solver for a forward solve; the only
    difference is that the inflow velocity is imposed through ``self._bc_val``
    (a copy of the velocity field) rather than the solution ``u`` directly, so
    tlm_adjoint can distinguish the boundary value from the unknown.
    """

    def setup(self, **kwargs):
        for name, field in kwargs.items():
            if name in self._fields.keys():
                self._fields[name].assign(field)
            elif isinstance(field, firedrake.Constant):
                self._fields[name] = firedrake.Constant(field)
            elif isinstance(field, firedrake.Function):
                self._fields[name] = field.copy(deepcopy=True)
            else:
                raise TypeError(
                    f"Input {name} field has type {type(field)}, "
                    "must be Constant or Function!"
                )

        u = self._fields["velocity"]
        V = u.function_space()

        # The one change from icepack: a distinct BC-value Function.
        self._bc_val = u.copy(deepcopy=True)
        if self._dirichlet_ids:
            bcs = firedrake.DirichletBC(V, self._bc_val, self._dirichlet_ids)
        else:
            bcs = None

        boundary_ids = V.mesh().exterior_facets.unique_markers
        ice_front_ids = list(
            set(boundary_ids) - set(self._dirichlet_ids + self._side_wall_ids)
        )
        _kwargs = {"side_wall_ids": self._side_wall_ids, "ice_front_ids": ice_front_ids}
        action = self._model.action(**self._fields, **_kwargs)
        F = firedrake.derivative(action, u)

        quad_degree = self._model.quadrature_degree(**self._fields)
        problem = firedrake.NonlinearVariationalProblem(
            F, u, bcs, form_compiler_parameters={"quadrature_degree": quad_degree}
        )
        self._solver = firedrake.NonlinearVariationalSolver(
            problem, solver_parameters=self._solver_parameters
        )

    def solve(self, **kwargs):
        if not hasattr(self, "_solver"):
            self.setup(**kwargs)
        else:
            for name, field in kwargs.items():
                if isinstance(field, firedrake.Function):
                    self._fields[name].assign(field)

        # Keep the imposed inflow velocity in sync with the current field.
        self._bc_val.assign(self._fields["velocity"])

        self._solver.solve()
        return self._fields["velocity"].copy(deepcopy=True)


def make_flow_solver(model, **kwargs):
    r"""``icepack.solvers.FlowSolver`` using the tlm_adjoint-safe diagnostic solver.

    Accepts the same keyword arguments as ``FlowSolver`` (``dirichlet_ids``,
    ``side_wall_ids``, ``diagnostic_solver_parameters``, ...); the diagnostic
    solver type is fixed to :class:`TLMPETScSolver`.
    """
    kwargs.pop("diagnostic_solver_type", None)
    return icepack.solvers.FlowSolver(
        model, diagnostic_solver_type=TLMPETScSolver, **kwargs
    )
