// Viewer methods (developing). The images of the render panel once their light
// is there: the camera's settings they are shown at, moved during the render or
// after it, and the picture made again from the light (negative.js) as they do.
//
// An image is a still (capturing.js) or a behold run (beholding.js). Of each
// this keeps, besides its own: { negative, over, highlight, meter, exposure,
// picture, camera }: the light held and what is laid over the picture; what the
// automatic exposure goes by; whether that is how the image is exposed unless
// the panel says otherwise, and at what where it is not; and the picture made
// last with the settings it was made at.

"use strict";

import * as K from "../constants.js";
import { Negative } from "../negative.js";
import { autoExposureTarget } from "./exposure.js";

/** The exposure a meter's `highlight` asks for. A view with no light at all is
 *  black at any, so there it is the default. */
export function exposureOf(highlight, whitePoint) {
  return highlight > 0 ? autoExposureTarget(highlight, whitePoint) : K.DEFAULT_EXPOSURE;
}

/** The panel's camera settings before one is moved: null is as the flight has
 *  it, and for `auto` (the automatic exposure) as the image itself says. */
export const unsetCamera = () =>
  ({ auto: null, exposure: null, whitePoint: null, contrast: null, gamma: null });

export const developing = {
  /** The camera's settings for `image`: { auto, exposure, whitePoint,
   *  contrast, gamma }. */
  cameraOf({ highlight = null, meter, exposure }) {
    const set = this.imageCamera;
    const auto = set.auto ?? meter;
    const whitePoint = set.whitePoint ?? this.toneMapWhitePoint;
    return {
      auto,
      exposure: !auto ? set.exposure ?? exposure
        : highlight === null ? exposure : exposureOf(highlight, whitePoint),
      whitePoint,
      contrast: set.contrast ?? this.contrast,
      gamma: set.gamma ?? this.toneMapGamma,
    };
  },

  /** The image the render panel shows, of its renderer and of the field
   *  flown, or null. */
  get shownImage() {
    return this.captureKind === "behold" ? this.beholdShown
      : this.still?.kind === this.captureKind ? this.still : null;
  },

  /** The camera of the panel's image, or of the one it would make. */
  get panelCamera() {
    return this.cameraOf(this.shownImage ?? this._imageStart(this.captureKind));
  },

  /** How an image by `kind` is exposed before its light is there. */
  _imageStart(kind) {
    if (kind === "behold") return { meter: true, exposure: K.DEFAULT_EXPOSURE };
    const { meter, exposure } = this._stillLook(kind);
    return { meter, exposure: meter ? this.exposure : exposure };
  },

  /** A slider of the panel's camera moved. Moving the exposure is choosing it
   *  by hand, as on a camera's body. */
  setImageCamera(name, value) {
    this.imageCamera[name] = value;
    if (name === "exposure") this.imageCamera.auto = false;
    this.developShown();
  },

  /** The automatic exposure on or off; off, it stays where the meter had it. */
  setImageAutoExposure(on) {
    this.imageCamera.exposure = this.panelCamera.exposure;
    this.imageCamera.auto = on;
    this.developShown();
  },

  /** Make the picture on the panel again where the camera has moved since. */
  developShown() {
    const image = this.shownImage;
    if (image?.picture && !sameCamera(image.camera, this.cameraOf(image))) {
      this._develop(image).catch((err) => this.ui.say(
        `The picture could not be made: ${err.message}`, 8));
    }
    this.ui.refreshImage();
  },

  _newNegative(size, options) {
    const { shaders: { tone }, negativeSource: negative } = this;
    return Negative.create(this.device, { tone, negative }, size, options);
  },

  /**
   * Make `image`'s picture from its light at the camera's settings as they
   * are now. One at a time: asked again meanwhile, it is made once more when
   * that one is there. Resolves when the picture is of the last asked for.
   */
  _develop(image) {
    image.stale = true;
    image.developing ??= (async () => {
      try {
        while (image.stale && !image.gone) {
          image.stale = false;
          const camera = this.cameraOf(image);
          const picture = await image.negative.develop(camera, image.over);
          if (image.gone) return;
          Object.assign(image, { picture, camera });
          this.ui.refreshImage();
        }
      } catch (err) {
        if (!image.gone) throw err;      // read as its buffers were let go
      } finally {
        image.developing = null;
      }
    })();
    return image.developing;
  },

  /** Let go of an image's light. */
  _dropImage(image) {
    if (!image) return;
    image.gone = true;
    image.negative?.destroy();
    image.negative = null;
  },

  /** Whether the picture as it is now is in a file: nothing has been added to
   *  it, nor the camera moved, since it was downloaded. */
  imageSaved(image) {
    const { saved } = image;
    return Boolean(saved) && saved.done === image.done &&
      sameCamera(saved.camera, this.cameraOf(image));
  },
};

/** Whether two cameras make the same picture of the same light. */
function sameCamera(a, b) {
  return ["exposure", "whitePoint", "contrast", "gamma"].every((k) => a[k] === b[k]);
}
