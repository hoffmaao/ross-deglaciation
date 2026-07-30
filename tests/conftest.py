r"""Make the tests import the package from *this* checkout.

``rossdeglac`` is normally an editable install, which may point at a different
working copy (e.g. when running from a git worktree). Prepending ``src`` keeps a
test run honest about which source tree it is exercising.
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
