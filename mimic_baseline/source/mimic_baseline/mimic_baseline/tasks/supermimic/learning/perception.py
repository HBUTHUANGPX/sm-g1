"""Compatibility export for :mod:`learning.modules.perception`.

Perception is optional and its implementation lives under ``modules`` so the
core learning package stays proprioceptive. This module keeps the historical
import path used by legacy checkpoints and external tools.
"""

from .modules.perception import *
from .modules.perception import __all__
