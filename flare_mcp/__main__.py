"""Entry point: `python -m flare_mcp` serves the tools over stdio.

The repository root (for `llm_perf`) is put on the path if it is not there already, so the command works from
any folder once this package can be found (run it from the repository root, or put the root on PYTHONPATH).
"""
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from flare_mcp.server import run_stdio  # noqa: E402

if __name__ == "__main__":
    run_stdio()
