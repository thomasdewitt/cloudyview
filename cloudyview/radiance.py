"""Radiance images: what the renderers compute, before it is a picture.

glimpse, witness and behold each return a RadianceImage: the radiance that
reaches every pixel, per colour channel, with no exposure, tone curve or
gamma in it. image.py turns one into a picture, as many times as wanted:

    view = cv.behold(field, camera=camera, sun=(120, 40))
    view.save("view.npz")                         # keep the expensive part
    cv.save_image(cv.to_image(view, exposure=1.5), "bright.png")
    cv.save_image(cv.to_image(view, exposure=0.5), "dark.png")

The unit is W m^-2 sr^-1 um^-1. The channels are red, green and blue, each the
mean over a band 0.05 um wide centred on BANDS_UM, the same bands as the phase
functions (scattering.py).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

BANDS_UM = (0.65, 0.55, 0.45)

# The sun's irradiance above the atmosphere on a surface facing it, at the
# mean distance of the earth, averaged over each band (W m^-2 um^-1): the
# ASTM E-490 air-mass-zero spectrum.
SUN_IRRADIANCE = (1588.0, 1859.0, 1891.0)

# Bumped when a file written by save() changes meaning.
FORMAT = 1


@dataclass
class RadianceImage:
    """Radiance per pixel and channel, and how it was made.

    Attributes
    ----------
    radiance : ndarray (height, width, 3), float32
        W m^-2 sr^-1 um^-1, red, green, blue; the first row is the top.
    standard_error : ndarray (height, width), float32, or None
        The standard error of each pixel's luminance, in the same unit, where
        the renderer measures one; None where it does not. behold does not:
        its tracer's own is too small wherever a sample was bright.
    metadata : dict
        What it shows and how it was made (renderer, camera, sun, samples).
        Plain values only, so that it can be written as JSON.
    """

    radiance: np.ndarray
    standard_error: Optional[np.ndarray] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        self.radiance = np.asarray(self.radiance, np.float32)
        if self.radiance.ndim != 3 or self.radiance.shape[2] != 3:
            raise ValueError("radiance is (height, width, 3); got shape "
                             f"{self.radiance.shape}")
        bad = int(np.count_nonzero(~np.isfinite(self.radiance)))
        if bad:
            raise ValueError(f"radiance has {bad} non-finite value(s)")
        if self.standard_error is not None:
            self.standard_error = np.asarray(self.standard_error, np.float32)
            if self.standard_error.shape != self.radiance.shape[:2]:
                raise ValueError(
                    "standard_error is one value a pixel, "
                    f"{self.radiance.shape[:2]}; got "
                    f"{self.standard_error.shape}")

    @property
    def size(self) -> tuple:
        """(width, height) in pixels."""
        return self.radiance.shape[1], self.radiance.shape[0]

    def save(self, path) -> Path:
        """Write everything to one .npz file, which load_radiance() reads."""
        path = Path(path)
        if path.suffix != ".npz":
            raise ValueError(f"a radiance image is saved as .npz; got {path}")
        arrays = {"radiance": self.radiance}
        if self.standard_error is not None:
            arrays["standard_error"] = self.standard_error
        np.savez_compressed(
            path, format=FORMAT, metadata=json.dumps(self.metadata),
            bands_um=BANDS_UM, unit="W m^-2 sr^-1 um^-1", **arrays)
        return path


def load_radiance(path) -> RadianceImage:
    """A RadianceImage written by RadianceImage.save()."""
    with np.load(path, allow_pickle=False) as z:
        if "radiance" not in z or "format" not in z:
            raise ValueError(f"{path} is not a saved radiance image")
        if int(z["format"]) != FORMAT:
            raise ValueError(f"{path} is radiance format {int(z['format'])}; "
                             f"this cloudyview reads format {FORMAT}")
        return RadianceImage(
            z["radiance"],
            z["standard_error"] if "standard_error" in z else None,
            json.loads(str(z["metadata"])))
