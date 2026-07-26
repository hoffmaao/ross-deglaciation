r"""Whittle-Matern prior / regularization, self-contained in this package.

Vendored and adapted from the MISMIP time-dependent DA pipeline
(``~/projects/mismip_time-dependent-da/prior.py``). Two flavours:

* **Spatial** (Stage 1 field controls ``theta_C``, ``theta_A``): the fenics_ice
  Whittle-Matern prior, so the inversion's regularization Hessian *is* the UQ
  prior precision operator ``A = delta_eff*M + gamma_eff*K``.
* **Temporal** (Stage 2 control ``s_D(t)``, a short series of scalar downstream
  surface elevations): a discrete second-difference smoothness plus a weak
  magnitude term - the 1-D analogue of the spatial mass+smoothness prior, which
  keeps ``s_D(t)`` from drifting on a spatially-uniform null space.

For a field ``theta`` with strength ``gamma`` and correlation length ``L_reg``:

    R(theta) = 0.5/area * gamma * \int [ theta^2 + L_reg^2 |grad theta|^2 ] dx
"""

L_REG = 7500.0  # correlation length (m), the one definition used everywhere


# --------------------------------------------------------------------------
# Spatial Whittle-Matern prior (field controls)
# --------------------------------------------------------------------------


def prior_operator_coeffs(gamma, area, L_reg=L_REG):
    r"""``(delta_eff, gamma_eff)`` for ``A = delta_eff*M + gamma_eff*K``.

    These are exactly the coefficients of the Hessian of
    :func:`regularization_form`, so inversion regularization and UQ prior are the
    same operator by construction.
    """
    gamma, area = float(gamma), float(area)
    return gamma / area, gamma * float(L_reg) ** 2 / area


def regularization_form(theta, gamma, area, L_reg=L_REG):
    r"""Prior energy ``0.5/area * gamma * (theta^2 + L_reg^2 |grad theta|^2) dx``."""
    from firedrake import dx, grad, inner

    coef = 0.5 * float(gamma) / float(area)
    return coef * (theta**2 + float(L_reg) ** 2 * inner(grad(theta), grad(theta))) * dx


def prior_bilinear_form(trial, test, gamma, area, L_reg=L_REG):
    r"""Prior precision bilinear form (the Hessian of :func:`regularization_form`)."""
    from firedrake import dx, grad, inner

    delta_eff, gamma_eff = prior_operator_coeffs(gamma, area, L_reg)
    return (
        delta_eff * inner(trial, test) + gamma_eff * inner(grad(trial), grad(test))
    ) * dx


# --------------------------------------------------------------------------
# Temporal prior (the s_D(t) control series)
# --------------------------------------------------------------------------


def temporal_regularization(values, gamma, prior_mean=0.0, magnitude_weight=1e-3):
    r"""Discrete smoothness prior for a scalar control series ``s_D(t)``.

    Penalizes the second difference of ``values`` (curvature in time) plus a weak
    pull of the whole series toward ``prior_mean`` (removing the constant null
    space, exactly as the spatial mass term does). ``values`` is a list of scalar
    tlm_adjoint/Firedrake Real-space control Functions ordered oldest-first.

    Returns a UFL-assemblable scalar expression built from the control values, so
    it can be added to a tlm_adjoint Functional and differentiated exactly.
    """
    import firedrake

    n = len(values)
    R = 0.0
    for i in range(1, n - 1):
        d2 = values[i + 1] - 2 * values[i] + values[i - 1]
        R = R + 0.5 * float(gamma) * d2 * d2
    for v in values:
        R = R + 0.5 * float(gamma) * float(magnitude_weight) * (v - prior_mean) ** 2
    # Wrap the (spatially-constant) scalar penalty into a form that assembles to
    # exactly R: the control values are Real-space Functions carrying the mesh,
    # so `(R / area) * dx` integrates to R. Divide the expression, not the form.
    mesh = values[0].function_space().mesh()
    one = firedrake.Function(firedrake.FunctionSpace(mesh, "R", 0)).assign(1.0)
    area = firedrake.assemble(one * firedrake.dx)
    return (R / area) * firedrake.dx
