from importlib.metadata import PackageNotFoundError, version

from . import pl, tl

try:
    __version__ = version("symnmf-modpca")
except PackageNotFoundError:  # running from source without installing
    __version__ = "unknown"

__all__ = ["tl", "pl"]
