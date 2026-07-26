r"""The model state that the two stages hand to each other."""

import dataclasses
import typing

import firedrake

#: Fields always present in a converged state.
REQUIRED_FIELDS = ("friction", "velocity", "thickness", "bed", "surface")
#: Fields written when available (Stage 1 produces them; older states may not).
OPTIONAL_FIELDS = ("fluidity", "thickness_downstream")


@dataclasses.dataclass
class ModelState:
    r"""A converged glacier state, portable between scripts and notebooks."""

    mesh: object
    friction: object
    velocity: object
    thickness: object
    bed: object
    surface: object
    #: Inferred ice fluidity (Stage 1, joint inversion). Optional.
    fluidity: typing.Optional[object] = None
    #: Downstream thickness ``h_D`` used at the terminus. Optional.
    thickness_downstream: typing.Optional[object] = None

    def save(self, filename):
        filename = _as_path(filename)
        filename.parent.mkdir(parents=True, exist_ok=True)
        with firedrake.CheckpointFile(str(filename), "w") as chk:
            chk.save_mesh(self.mesh)
            # Record the mesh name so load() can round-trip a non-default mesh
            # (e.g. the synthetic RectangleMesh, whose name is the domain name).
            chk.set_attr("/", "mesh_name", self.mesh.name)
            for name in REQUIRED_FIELDS:
                chk.save_function(getattr(self, name), name=name)
            for name in OPTIONAL_FIELDS:
                field = getattr(self, name)
                if field is not None:
                    chk.save_function(field, name=name)
        return filename

    @staticmethod
    def load(filename) -> "ModelState":
        with firedrake.CheckpointFile(str(_as_path(filename)), "r") as chk:
            try:
                mesh_name = chk.get_attr("/", "mesh_name")
                mesh = chk.load_mesh(mesh_name)
            except (KeyError, AttributeError, RuntimeError):
                mesh = chk.load_mesh()
            fields = {
                name: chk.load_function(mesh, name=name) for name in REQUIRED_FIELDS
            }
            for name in OPTIONAL_FIELDS:
                try:
                    fields[name] = chk.load_function(mesh, name=name)
                except (KeyError, RuntimeError):
                    pass  # absent in older checkpoints
        return ModelState(mesh=mesh, **fields)


def _as_path(filename):
    import pathlib

    return pathlib.Path(filename)
