"""CloudyView: 3D cloud field visualization toolkit.

Library usage:

    import cloudyview as cv

    field = cv.load("cloud.nc")                        # -> CloudField
    cam = cv.Camera(position=(0, -0.8, -0.95), azimuth=0, elevation=35)

    albedo = cv.peek(field)                            # (ny, nx) array
    img = cv.glimpse(field, camera=cam, size=(600, 400))   # (H, W, 3) array
    light = cv.bake(field, sun_azimuth=120, sun_elevation=40)  # BakedLight
    view = cv.witness(field, camera=cam, light=light)  # -> RadianceImage
    view = cv.behold(field, camera=cam, spp=1024)      # -> RadianceImage
    img = cv.to_image(view, exposure=2.0)              # (H, W, 3) array

Note: the public render functions shadow the same-named submodules on the
package (``cv.peek`` is the function). The submodules stay importable
directly, e.g. ``from cloudyview.glimpse import NestedLevel``.
"""

__version__ = "0.2.0"

from importlib import import_module
import sys
from types import ModuleType

from . import io
from . import optical_depth
from . import domain
from .optical_depth import vertically_integrated_optical_depth
from .domain import DomainGeometry, compute_domain_geometry
from .field import CloudField, load
from .camera import Camera
from .radiance import RadianceImage, load_radiance


def peek(*args, **kwargs):
    """Lazily call :func:`cloudyview.peek.peek`."""
    return import_module(".peek", __name__).peek(*args, **kwargs)


def glimpse(*args, **kwargs):
    """Lazily call :func:`cloudyview.glimpse.glimpse`."""
    return import_module(".glimpse", __name__).glimpse(*args, **kwargs)


def witness(*args, **kwargs):
    """Lazily call :func:`cloudyview.witness.witness`."""
    return import_module(".witness", __name__).witness(*args, **kwargs)


def bake(*args, **kwargs):
    """Lazily call :func:`cloudyview.witness.bake`."""
    return import_module(".witness", __name__).bake(*args, **kwargs)


def load_light(path):
    """Read a light saved with BakedLight.save (``cv.bake(...).save(path)``)."""
    return import_module(".soar.lightbake", __name__).BakedLight.load(path)


def behold(*args, **kwargs):
    """Lazily call :func:`cloudyview.behold.behold`."""
    return import_module(".behold", __name__).behold(*args, **kwargs)


def save_image(*args, **kwargs):
    """Lazily call :func:`cloudyview.image.save_image`."""
    return import_module(".image", __name__).save_image(*args, **kwargs)


def to_image(*args, **kwargs):
    """Lazily call :func:`cloudyview.image.to_image`."""
    return import_module(".image", __name__).to_image(*args, **kwargs)


def quantize_uint8(*args, **kwargs):
    """Lazily call :func:`cloudyview.image.quantize_uint8`."""
    return import_module(".image", __name__).quantize_uint8(*args, **kwargs)


class _CloudyViewModule(ModuleType):
    """Keep the public render functions from being replaced by their modules.

    ``cv.glimpse`` is the render function, and ``cloudyview.glimpse`` is also
    a submodule. Python's import machinery sets the package attribute to the
    submodule when it is loaded, which would replace the function; this keeps
    the function.
    """

    _public_renderers = frozenset(("peek", "glimpse", "witness", "behold"))

    def __setattr__(self, name, value):
        if name in self._public_renderers and isinstance(value, ModuleType):
            self.__dict__[f"_{name}_module"] = value
            return
        super().__setattr__(name, value)


sys.modules[__name__].__class__ = _CloudyViewModule

__all__ = ["io", "optical_depth", "domain",
           "vertically_integrated_optical_depth",
           "DomainGeometry", "compute_domain_geometry",
           "CloudField", "load", "Camera",
           "RadianceImage", "load_radiance", "to_image",
           "peek", "glimpse", "witness", "bake", "load_light", "behold",
           "save_image", "quantize_uint8"]
