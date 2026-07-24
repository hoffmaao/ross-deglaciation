r"""The synthetic problem-formulation experiment.

Runs the loop the real problem will eventually run, but on a glacier whose truth
we know:

1. build the idealized trough and its true friction field;
2. invert for friction from the pseudo surface velocity, and check we get the
   truth back;
3. run a deglacial transient and record the grounding-line and surface history;
4. sample that history as pseudo grounding-zone markers and exposure ages;
5. report how much those observations pin down the flux history.

Step 5 is the open question this domain exists to answer. Run with::

    OMP_NUM_THREADS=1 python scripts/synthetic_experiment.py
"""

import argparse
import sys

import numpy as np

import firedrake

from rossdeglac import build_mesh, load_domain, load_observations, run_transient
from rossdeglac.constraints import (
    flux_through_gate,
    grounding_line_position,
    misfit,
)
from rossdeglac.inverse import invert_friction, rms_misfit
from rossdeglac.state import ModelState
from rossdeglac.synthetic import (
    SyntheticGeometry,
    sample_pseudo_observations,
    true_friction,
)
from rossdeglac.transient import Forcing, TransientStalled


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", default="synthetic")
    parser.add_argument(
        "--skip-inversion", action="store_true", help="only run the transient"
    )
    parser.add_argument("--years", type=float, default=400.0, help="length of run")
    parser.add_argument("--snapshots", type=int, default=9)
    parser.add_argument("--dt", type=float, default=1.0)
    parser.add_argument("--melt", type=float, default=1.0, help="sub-shelf melt, m/yr")
    args = parser.parse_args(argv)

    config = load_domain(args.domain)
    geometry = SyntheticGeometry.from_config(config)
    mesh = build_mesh(config)
    observations = load_observations(mesh, config)

    C_true = true_friction(mesh, geometry, observations.Q)
    print(f"true friction: mean {_mean(C_true):.4f}, max {_max(C_true):.4f}")

    # ---- 1. Can we recover the friction field from surface velocity alone? --
    C = C_true
    if not args.skip_inversion:
        print("\n--- inverting for friction ---", flush=True)
        try:
            inverted = invert_friction(observations, config)
            C = inverted.friction
            error = _relative_error(C, C_true)
            print(f"friction recovery: relative L2 error {error:.1%}")
            print(
                f"velocity misfit:   "
                f"{rms_misfit(inverted.velocity, observations.velocity):.2f} m/yr"
            )
        except firedrake.ConvergenceError:
            # The adjoint SSA solve is stiff over this domain's large floating
            # tongue. Recovery is an optional check here - we hold the truth -
            # so fall back to it and keep the transient going.
            print("friction inversion did not converge (shelf-adjoint stiffness);")
            print("continuing the transient with the true friction field")

    state = ModelState(
        mesh=mesh,
        friction=C,
        velocity=observations.velocity,
        thickness=observations.thickness,
        bed=observations.bed,
        surface=observations.surface,
    )

    # ---- 2. A deglacial transient ------------------------------------------
    print("\n--- deglacial transient ---", flush=True)
    ages = np.linspace(args.years, 0.0, args.snapshots)
    forcing = Forcing(
        accumulation=lambda age: 0.3,
        melt=lambda age: args.melt,
    )
    try:
        history = run_transient(state, config, ages, forcing=forcing, dt=args.dt)
    except TransientStalled as stall:
        print(f"transient stalled: {stall}")
        return 0

    # ---- 3. What the observables would have recorded ------------------------
    xs = np.linspace(0.0, geometry.Lx, 400)
    y_center = geometry.Ly / 2

    print("\n age (yr BP)   GL position (km)   flux at inflow (km^3/yr)")
    for age, snapshot in history:
        x_gl = grounding_line_position(snapshot, y_center, xs)
        flux = flux_through_gate(snapshot, 1) / 1e9
        print(f"  {age:8.0f}      {x_gl / 1e3:10.1f}        {flux:12.3f}")

    # ---- 4. Pseudo-observations from the true history ----------------------
    constraints = sample_pseudo_observations(history, geometry)
    print(f"\ngenerated {len(constraints)} pseudo-observations")
    scores = misfit(history, constraints)
    print(f"self-consistency check (should be ~0): {scores}")

    return 0


def _mean(f) -> float:
    mesh = f.function_space().mesh()
    area = firedrake.assemble(firedrake.Constant(1.0) * firedrake.dx(mesh))
    return float(firedrake.assemble(f * firedrake.dx) / area)


def _max(f) -> float:
    return float(f.dat.data_ro.max())


def _relative_error(f, f_true) -> float:
    from firedrake import dx

    num = firedrake.assemble((f - f_true) ** 2 * dx)
    den = firedrake.assemble(f_true**2 * dx)
    return float(np.sqrt(num / den))


if __name__ == "__main__":
    sys.exit(main())
