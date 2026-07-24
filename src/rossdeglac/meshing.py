r"""Turning GeoJSON outlines into Firedrake meshes.

``icepack.meshing.collection_to_geo`` - used by the original notebooks - relies
on ``pygmsh.built_in``, an API removed in pygmsh 7, and pygmsh is not installed
in the current environment. The supported path is ``collection_to_gmsh``, which
drives the gmsh Python API directly. Its ``lcar`` argument is accepted but never
applied, so element size is set here through gmsh's own options.
"""

import geojson
import gmsh

import firedrake

import icepack.meshing

from .config import DomainConfig


def build_mesh(config: DomainConfig, force: bool = False, verbose: bool = False):
    r"""Return the Firedrake mesh for a domain, generating it if needed.

    Parameters
    ----------
    config
        The domain to mesh.
    force
        Regenerate the ``.msh`` file even if one already exists.
    """
    if config.synthetic:
        from .synthetic import build_synthetic_mesh

        return build_synthetic_mesh(config)

    if force or not config.mesh_path.exists():
        generate_msh(config, verbose=verbose)

    return firedrake.Mesh(str(config.mesh_path))


def generate_msh(config: DomainConfig, verbose: bool = False) -> None:
    r"""Write ``meshes/<name>.msh`` from the domain outline."""
    outline = read_outline(config)
    config.mesh_path.parent.mkdir(parents=True, exist_ok=True)

    if not gmsh.is_initialized():
        gmsh.initialize()
    try:
        gmsh.option.setNumber("Mesh.MeshSizeMax", config.mesh.lcar)
        if config.mesh.lcar_min is not None:
            gmsh.option.setNumber("Mesh.MeshSizeMin", config.mesh.lcar_min)
        geometry = icepack.meshing.collection_to_gmsh(outline, name=config.name)
        geometry.write(str(config.mesh_path), verbose=verbose)
    finally:
        gmsh.finalize()


def read_outline(config: DomainConfig):
    r"""Load the GeoJSON FeatureCollection describing a domain boundary."""
    with open(config.outline_path, "r") as outline_file:
        return geojson.load(outline_file)


def exterior_ids(mesh) -> list:
    r"""Every boundary marker actually present in a mesh.

    The original notebooks hard-coded ``[1, ..., 7]``, which happens to be right
    for Amundsen, Beardmore and Nimrod but silently leaves boundary segments
    unconstrained on domains with more of them - Byrd has 13, Reedy 15.
    """
    return sorted(int(index) for index in mesh.exterior_facets.unique_markers)


def dirichlet_ids(config: DomainConfig, mesh) -> list:
    r"""Boundary IDs to constrain to the observed velocity.

    Falls back to every exterior boundary when the domain does not name them,
    minus anything listed as a free-slip side wall.
    """
    ids = config.dirichlet_ids
    if ids is None:
        ids = exterior_ids(mesh)
    return [index for index in ids if index not in config.side_wall_ids]
