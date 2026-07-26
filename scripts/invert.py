r"""Stage 1: infer modern traction and fluidity for one or more domains.

    python scripts/invert.py beardmore nimrod
    python scripts/invert.py --all
"""

import argparse
import sys

from rossdeglac import (
    available_domains,
    build_mesh,
    invert,
    load_domain,
    load_observations,
)
from rossdeglac.meshing import boundary_roles


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("domains", nargs="*", help="domain names")
    parser.add_argument("--all", action="store_true", help="every configured domain")
    parser.add_argument("--remesh", action="store_true", help="regenerate the mesh")
    parser.add_argument(
        "--no-ramp",
        action="store_true",
        help="disable the flotation ramp on basal drag",
    )
    args = parser.parse_args(argv)

    names = [path.stem for path in available_domains()] if args.all else args.domains
    if not names:
        parser.error("name at least one domain, or pass --all")

    failures = []
    for name in names:
        config = load_domain(name)
        print(f"=== {config.name} ===", flush=True)
        try:
            mesh = build_mesh(config, force=args.remesh)
            print(f"  boundary roles: {boundary_roles(config, mesh)}")
            observations = load_observations(mesh, config)
            state = invert(observations, config, ramp=not args.no_ramp)
            path = state.save(config.run_dir / "modern_state.h5")
            print(f"  wrote {path.relative_to(config.run_dir.parents[1])}")
        except Exception as error:  # isolate each domain so the batch continues
            print(f"  FAILED: {type(error).__name__}: {error}")
            failures.append(name)

    if failures:
        print(f"\n{len(failures)} of {len(names)} failed: {', '.join(failures)}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
