r"""Transantarctic outlet glacier modeling for the Ross deglaciation.

Typical use::

    from rossdeglac import load_domain, build_mesh, load_observations, invert_friction

    config = load_domain("beardmore")
    mesh = build_mesh(config)
    obs = load_observations(mesh, config)
    state = invert_friction(obs, config)
    state.save(config.run_dir / "modern_state.h5")
"""

from .config import DomainConfig, available_domains, load_domain, repo_root
from .inverse import invert_friction, rms_misfit
from .meshing import build_mesh, dirichlet_ids, exterior_ids, generate_msh
from .observations import Observations, load_observations
from .state import ModelState
from .transient import Forcing, TransientStalled, run_transient

__all__ = [
    "DomainConfig",
    "Forcing",
    "ModelState",
    "Observations",
    "TransientStalled",
    "available_domains",
    "build_mesh",
    "dirichlet_ids",
    "exterior_ids",
    "generate_msh",
    "invert_friction",
    "load_domain",
    "load_observations",
    "repo_root",
    "rms_misfit",
    "run_transient",
]
