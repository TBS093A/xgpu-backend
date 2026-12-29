"""Official Python SDK & CLI for the XGPU compute, serving, and AI platform."""

from .client import XgpuClient, XgpuError
from .config import XgpuConfig, load_config, save_config

__version__ = "0.1.0"

__all__ = [
    "XgpuClient",
    "XgpuConfig",
    "XgpuError",
    "__version__",
    "load_config",
    "save_config",
]
