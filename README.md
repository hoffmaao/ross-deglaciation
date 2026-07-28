# ross-deglaciation

Modeling of Transantarctic outlet glaciers and their response to Ross Ice Shelf
deglaciation.

## What this is

A set of ice-flow experiments over the outlet glaciers that drain the East
Antarctic ice sheet through the Transantarctic Mountains (TAM) into the Ross
embayment: Byrd, Nimrod, Beardmore, Scott, Amundsen and Reedy. The scientific
goal is to **constrain past ice fluxes through these outlets** using
observations that are usually left on the table:

- **marine grounding-zone markers** - biochemical and sedimentary facies in Ross
  Sea cores that record whether a site was grounded, sub-shelf or open marine at
  a given time;
- **cosmogenic exposure ages** - dates at which bedrock and erratics on the
  valley walls emerged from thinning ice.

Both are threshold-crossing constraints on a *history*, not measurements of a
field at one instant, so the code is organized around forward operators that
predict what each instrument would have recorded from a simulated deglaciation.

These build on the per-glacier inversions in
[danshapero/beardmore](https://github.com/danshapero/beardmore) and on the
Amundsen, Beardmore and Nimrod notebooks that seeded this repository (preserved
verbatim under `legacy/`).

> **Naming.** `amundsen` here is **Amundsen Glacier** (86.1S, 161.8W, Queen
> Maud Mountains), not the Amundsen Sea Embayment in West Antarctica.

## Layout

```
domains/         one TOML per glacier - the only per-glacier knobs
meshes/          outline GeoJSON (source of truth); .msh/.geo are generated
src/rossdeglac/  the package
scripts/         CLI entry points
legacy/          the original per-glacier notebooks, unmodified
runs/            checkpoint outputs (git-ignored)
```

The package:

| module | responsibility |
|---|---|
| `config` | load a domain's TOML into a `DomainConfig` |
| `meshing` | outline -> Firedrake mesh; boundary IDs and roles from the mesh |
| `observations` | BedMachine + MEaSUREs fields on a mesh |
| `physics` | shared ice physics: terminus condition, grounding-zone flux |
| `inverse` | Stage 1: joint snapshot inversion for traction and fluidity |
| `paleo` | Stage 2: time-dependent inversion for the downstream surface history |
| `transient` | Stage 2 forward model driven by a downstream-thickness history |
| `dual` | icepack2 dual/mixed SSA forward model, solvable at zero thickness |
| `tlm_flow` | tlm_adjoint-compatible flow solver with a tapeable Dirichlet BC |
| `misfit` | discrete-observation l2 likelihood (vendored from the MISMIP DA) |
| `prior` | Whittle-Matern spatial and temporal priors (vendored from the MISMIP DA) |
| `state` | read/write the `ModelState` scripts hand each other |
| `constraints` | paleo forward operators; the data-ingest seam |
| `synthetic` | idealized glacier with a known answer |
| `plotting` | map plots over the MOA mosaic |

## Environment

Everything runs in the Firedrake 2026 environment:

```sh
source ~/venv-firedrake-2026/bin/activate
export OMP_NUM_THREADS=1
pip install -e .          # once
```

## Usage

Invert for modern basal friction, one or more domains:

```sh
python scripts/invert.py beardmore nimrod
python scripts/invert.py --all
```

In code:

```python
from rossdeglac import load_domain, build_mesh, load_observations, invert

config = load_domain("beardmore")
mesh = build_mesh(config)
obs = load_observations(mesh, config)
state = invert(obs, config)
state.save(config.run_dir / "modern_state.h5")
```

## The synthetic case

`domains/synthetic.toml` defines an idealized confined outlet with a bed sill,
a chosen "true" friction field, and pseudo-observations of exactly the kind we
plan to use. It exists so the inverse problem can be developed against a known
answer: on a real glacier we never see the friction, the past grounding-line
history or the flux, so we cannot tell whether a fit has recovered them. The
sill gives the grounding line a stable resting position with an unstable
retrograde reach upstream, so two different retreat histories can produce nearly
the same modern geometry - the discrimination problem the paleo constraints
exist to solve.

## Status

- [x] shared package; per-domain configs; six real domains + synthetic
- [x] Stage 1: joint traction + fluidity snapshot inversion, ported to Firedrake 2026
- [x] CFL-aware deglacial transient
- [x] paleo forward operators (exposure age, grounding-zone)
- [x] Stage 2 machinery: tlm_adjoint time-dependent inversion for `s_D(t)` (`paleo`)
- [x] dual momentum: composite flow law (Glen on the true thickness plus a
      linear regulariser on a fixed reference thickness), so the solve stays
      well-posed where the ice thins to exactly zero at the laterally-confining
      margins and the terminus; converges on the outlet geometry and tapes with
      tlm_adjoint (BC-free by default; inflow enters through the mass balance,
      not a velocity Dirichlet BC)
- [ ] dual-form forward wiring: dual-native synthetic truth, VI mass
      transient; then re-point Stage 2 at it
- [ ] real constraint database (`constraints.load_constraints` is the seam)
- [ ] thermomechanical coupling (see `legacy/amundsen-hybrid.ipynb`)

## Porting notes

The legacy notebooks were written against an earlier Firedrake/icepack. Carried
into the package with fixes:

- `firedrake.interpolate(expr, Q)` now returns a symbolic `Interpolate`, not a
  `Function`; assembling is explicit via `firedrake.Function(Q).interpolate(...)`.
- Dirichlet boundary IDs were hard-coded `[1..7]`, correct only for Amundsen,
  Beardmore and Nimrod. Byrd has 13 boundary segments and Scott 5, so the IDs
  are now read from the mesh.
- Surface elevation used `s = h + bed`, wrong where the ice is afloat; now
  `icepack.compute_surface`.
- `icepack.meshing.collection_to_geo` needs a removed pygmsh API; meshing goes
  through `collection_to_gmsh`.
