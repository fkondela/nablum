from importlib.metadata import version, PackageNotFoundError

from .core import *

try:
    __version__ = version("nablum")
except PackageNotFoundError:
    __version__ = "0.0.0"
