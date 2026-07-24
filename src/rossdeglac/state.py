r"""Reading and writing the model state that experiments hand to each other."""

import dataclasses
import pathlib

import firedrake

#: Field name -> attribute name, as stored in the checkpoint file.
FIELDS = {
    "friction": "friction",
    "velocity": "velocity",
    "thickness": "thickness",
    "bed": "bed",
    "surface": "surface",
}


@dataclasses.dataclass
class ModelState:
    r"""A converged glacier state, portable between scripts and notebooks."""

    mesh: object
    friction: object
    velocity: object
    thickness: object
    bed: object
    surface: object

    def save(self, filename) -> pathlib.Path:
        filename = pathlib.Path(filename)
        filename.parent.mkdir(parents=True, exist_ok=True)
        with firedrake.CheckpointFile(str(filename), "w") as chk:
            chk.save_mesh(self.mesh)
            for name, attribute in FIELDS.items():
                chk.save_function(getattr(self, attribute), name=name)
        return filename

    @staticmethod
    def load(filename) -> "ModelState":
        with firedrake.CheckpointFile(str(filename), "r") as chk:
            mesh = chk.load_mesh()
            fields = {
                attribute: chk.load_function(mesh, name=name)
                for name, attribute in FIELDS.items()
            }
        return ModelState(mesh=mesh, **fields)
