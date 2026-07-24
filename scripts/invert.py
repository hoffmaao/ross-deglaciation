r"""Infer basal friction for one or more domains.

    python scripts/invert.py beardmore nimrod
    python scripts/invert.py --all
"""

import argparse
import sys

from rossdeglac import (
    available_domains,
    build_mesh,
    invert_friction,
    load_domain,
    load_observations,
)
from rossdeglac.meshing import exterior_ids


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("domains", nargs="*", help="domain names")
    parser.add_argument("--all", action="store_true", help="every configured domain")
    parser.add_argument("--remesh", action="store_true", help="regenerate the mesh")
    parser.add_argument(
        "--no-ramp",
        action="store_true",
        help="disable the flotation ramp on basal drag (matches the legacy notebooks)",
    )
    args = parser.parse_args(argv)

    names = [path.stem for path in available_domains()] if args.all else args.domains
    if not names:
        parser.error("name at least one domain, or pass --all")

    for name in names:
        config = load_domain(name)
        print(f"=== {config.name} ===", flush=True)
        mesh = build_mesh(config, force=args.remesh)
        print(f"  boundary ids: {exterior_ids(mesh)}")
        observations = load_observations(mesh, config)
        state = invert_friction(observations, config, ramp=not args.no_ramp)
        path = state.save(config.run_dir / "modern_state.h5")
        print(f"  wrote {path.relative_to(config.run_dir.parents[1])}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
