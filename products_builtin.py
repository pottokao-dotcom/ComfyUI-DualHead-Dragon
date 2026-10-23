"""Registers the Qwen3-4B and extra Qwen3-VL-8B products. Kept out of products/__init__.py so that package imports without comfy."""
from .products import klein, qwen3vl_8b, zimage  # noqa: F401
try:   # comfy builds without MOSS-Image (before 2026-10-16) simply lack the product
    from .products import moss  # noqa: F401
except ImportError:
    pass
