"""Bundled local embedding model data.

The model is shipped inside the ``unboundcode`` wheel so a normal install has
the ONNX weights before the first memory write. ``importlib.resources`` keeps
this working from a source checkout, an editable install, and a wheel.
"""

from importlib.resources import files
from pathlib import Path

BGE_SMALL = Path(str(files(__package__).joinpath("bge-small-en-v1.5")))

__all__ = ["BGE_SMALL"]
