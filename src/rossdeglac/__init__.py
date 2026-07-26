r"""Transantarctic outlet glacier modeling for the Ross deglaciation.

Two-stage inverse framework:

* **Stage 1** - :func:`invert` infers modern basal traction and ice fluidity
  from surface elevation and velocity.
* **Stage 2** - :mod:`rossdeglac.paleo` infers the downstream surface-elevation
  history ``s_D(t)`` from the record of past surface-elevation change (the
  downstream thickness follows the local bed, ``h_D = s_D - bed``), yielding
  the grounding-zone flux history.

Typical Stage 1 use::

    from rossdeglac import load_domain, build_mesh, load_observations, invert

    config = load_domain("beardmore")
    mesh = build_mesh(config)
    obs = load_observations(mesh, config)
    state = invert(obs, config)
    state.save(config.run_dir / "modern_state.h5")
"""

from .config import DomainConfig, available_domains, load_domain, repo_root
from .inverse import invert, rms_misfit
from .meshing import (
    boundary_roles,
    build_mesh,
    exterior_ids,
    generate_msh,
    inflow_ids,
    terminus_ids,
)
from .observations import Observations, load_observations
from .physics import grounding_zone_flux, height_above_flotation, terminus
from .state import ModelState
from .transient import TransientStalled, run_forward

__all__ = [
    "DomainConfig",
    "ModelState",
    "Observations",
    "TransientStalled",
    "available_domains",
    "boundary_roles",
    "build_mesh",
    "exterior_ids",
    "generate_msh",
    "grounding_zone_flux",
    "height_above_flotation",
    "inflow_ids",
    "invert",
    "load_domain",
    "load_observations",
    "repo_root",
    "rms_misfit",
    "run_forward",
    "terminus",
    "terminus_ids",
]
