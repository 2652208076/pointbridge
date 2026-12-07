"""PointBridge - a video -> point-cloud -> calibrated world tool with CLI and MCP control."""
from .util import VERSION

__all__ = ["VERSION", "pipeline", "run"]
__version__ = VERSION


def run(*args, **kwargs):
    from .pipeline import run as _run
    return _run(*args, **kwargs)
