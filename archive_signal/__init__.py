"""archive-signal: turning degraded historical archives into data you can trust."""
from . import align, correct, detect, downstream  # noqa: F401

__all__ = ["align", "correct", "detect", "downstream"]
