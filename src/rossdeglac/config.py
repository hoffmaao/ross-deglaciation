r"""Domain configuration.

Every glacier we model - real or synthetic - is described by a single TOML file
in ``domains/``. The rest of the package takes a :class:`DomainConfig` and needs
to know nothing else about which glacier it is working on.
"""

import dataclasses
import pathlib
import typing

try:
    import tomllib
except ImportError:  # python < 3.11
    import tomli as tomllib


def repo_root() -> pathlib.Path:
    r"""Absolute path to the top of the repository."""
    return pathlib.Path(__file__).resolve().parents[2]


@dataclasses.dataclass(frozen=True)
class Mesh:
    r"""How to turn an outline into a triangulation."""

    #: Target element size in meters.
    lcar: float = 5e3
    #: Minimum element size; ``None`` lets gmsh choose.
    lcar_min: typing.Optional[float] = None


@dataclasses.dataclass(frozen=True)
class Inversion:
    r"""Settings for the friction inversion.

    The defaults reproduce the values used in the original per-glacier
    notebooks so that results stay comparable.
    """

    #: Smoothing length in the initial driving-stress fit, in meters.
    driving_stress_smoothing: float = 10e3
    #: Fraction of driving stress assigned to basal drag in the first guess.
    friction_fraction: float = 0.5
    #: Regularization length for the log-friction field, in meters.
    regularization_length: float = 10e3
    #: Assumed velocity error standard deviation, in meters/year.
    velocity_sigma: float = 5.0
    #: Depth-averaged ice temperature, in Kelvin.
    temperature: float = 260.0
    gradient_tolerance: float = 1e-4
    step_tolerance: float = 1e-1
    max_iterations: int = 50


@dataclasses.dataclass(frozen=True)
class DomainConfig:
    name: str
    #: Human-readable description.
    description: str = ""
    #: Outline file, relative to ``meshes/`` unless absolute.
    outline: typing.Optional[str] = None
    #: Boundary IDs to hold at the observed velocity. ``None`` means *every*
    #: exterior boundary of the mesh, discovered at solve time.
    dirichlet_ids: typing.Optional[list] = None
    #: Boundary IDs treated as free-slip side walls.
    side_wall_ids: list = dataclasses.field(default_factory=list)
    #: Padding around the outline for basemap plots, in meters.
    plot_padding: float = 30e3
    #: True for idealized domains that are generated rather than meshed.
    synthetic: bool = False
    #: Free-form parameters consumed by :mod:`rossdeglac.synthetic`.
    geometry: dict = dataclasses.field(default_factory=dict)
    mesh: Mesh = dataclasses.field(default_factory=Mesh)
    inversion: Inversion = dataclasses.field(default_factory=Inversion)

    @property
    def outline_path(self) -> pathlib.Path:
        if self.outline is None:
            raise ValueError(f"domain {self.name!r} has no outline (synthetic?)")
        path = pathlib.Path(self.outline).expanduser()
        if not path.is_absolute():
            path = repo_root() / "meshes" / path
        return path

    @property
    def mesh_path(self) -> pathlib.Path:
        return repo_root() / "meshes" / f"{self.name}.msh"

    @property
    def run_dir(self) -> pathlib.Path:
        return repo_root() / "runs" / self.name


def load_domain(name: str) -> DomainConfig:
    r"""Read ``domains/<name>.toml`` into a :class:`DomainConfig`.

    Parameters
    ----------
    name
        Domain name, e.g. ``"beardmore"``. A path to a TOML file also works.
    """
    path = pathlib.Path(name)
    if path.suffix != ".toml":
        path = repo_root() / "domains" / f"{name}.toml"
    if not path.exists():
        available = ", ".join(sorted(d.stem for d in available_domains()))
        raise FileNotFoundError(f"no domain {name!r}; available: {available}")

    with open(path, "rb") as config_file:
        data = tomllib.load(config_file)

    data.setdefault("name", path.stem)
    data["mesh"] = Mesh(**data.get("mesh", {}))
    data["inversion"] = Inversion(**data.get("inversion", {}))
    return DomainConfig(**data)


def available_domains() -> list:
    r"""Every domain TOML file in the repository."""
    return sorted((repo_root() / "domains").glob("*.toml"))
