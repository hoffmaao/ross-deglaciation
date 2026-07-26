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

    The original notebooks hard-coded ``[1, ..., 7]``, correct only for Amundsen,
    Beardmore and Nimrod (Byrd has 13 segments, Scott 5), so roles are resolved
    against this instead.
    """
    return sorted(int(index) for index in mesh.exterior_facets.unique_markers)


def boundary_roles(config: DomainConfig, mesh) -> dict:
    r"""Resolve and validate the inflow / terminus / side-wall partition.

    icepack treats every exterior boundary that is neither Dirichlet (inflow)
    nor side wall as the ice front where the terminus condition acts. So the
    inflow must be named explicitly and must exclude the downstream boundary -
    otherwise there is no ice front and ``h_D`` has nothing to act on.

    Returns a dict with ``inflow``, ``terminus`` and ``side_wall`` id lists.
    Raises if the declared terminus disagrees with what icepack would derive.
    """
    exterior = set(exterior_ids(mesh))
    side_wall = [i for i in (config.side_wall_ids or []) if i in exterior]

    if config.inflow_ids is None:
        raise ValueError(
            f"domain {config.name!r} does not declare inflow_ids; the terminus "
            "framework needs the inflow boundary named so the remainder can be "
            "the ice front (see rossdeglac.physics.terminus)"
        )
    inflow = [i for i in config.inflow_ids if i in exterior]

    derived_terminus = sorted(exterior - set(inflow) - set(side_wall))
    if config.terminus_ids is not None:
        declared = sorted(i for i in config.terminus_ids if i in exterior)
        if declared != derived_terminus:
            raise ValueError(
                f"domain {config.name!r}: declared terminus_ids {declared} do "
                f"not match icepack's ice front {derived_terminus} (= exterior "
                "minus inflow minus side walls). Fix inflow_ids/side_wall_ids."
            )
    if not derived_terminus:
        raise ValueError(
            f"domain {config.name!r} leaves no ice-front boundary; inflow_ids "
            "and side_wall_ids together cover the whole exterior, so there is "
            "no terminus for the downstream thickness to act on."
        )

    return {"inflow": inflow, "terminus": derived_terminus, "side_wall": side_wall}


def inflow_ids(config: DomainConfig, mesh) -> list:
    r"""Dirichlet (inflow) boundary IDs."""
    return boundary_roles(config, mesh)["inflow"]


def terminus_ids(config: DomainConfig, mesh) -> list:
    r"""Downstream / grounding-zone (ice-front) boundary IDs."""
    return boundary_roles(config, mesh)["terminus"]
