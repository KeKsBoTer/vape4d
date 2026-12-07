from . import utils
from .render import render

try:
    # check if ipython is available
    import IPython as _

    from .viewer import ViewerSettings, VolumeViewer, viewer
except ImportError:
    pass

from . import vape4d as vape_py

__doc__ = vape_py.__doc__
if hasattr(vape_py, "__all__"):
    __all__ = vape_py.__all__
