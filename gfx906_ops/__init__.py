"""gfx906_ops native HIP operator package for Krea 2 on AMD MI50 / Vega 20."""
from .comfy_kitchen_gfx906 import install, is_gfx906_device

__all__ = ["install", "is_gfx906_device"]
