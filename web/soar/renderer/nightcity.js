// Renderer methods (nightcity). The sample of a frame over the night city: the
// city's own passes (passgraph.js) find and light what stands under each
// pixel, witness's march goes through the clouds before it, from a ray for
// every pixel or one in a few (the stride), and the picture is made of the
// two (shader/city/cloudlayer.wgsl). cloudyview/soar/nightcity.py is the
// Python host's twin.

"use strict";

import { guardAllocation, retireAfterSubmittedWork } from "../gpu.js";
import { CLOUD_LAYER_FORMAT } from "./formats.js";

export const nightcity = {
  /**
   * Give a target set what a frame over the city writes on the way to its
   * sample: `targets.surface`, the textures of its passes, and
   * `targets.clouds`, the layer of clouds with a ray every `stride` pixels,
   * with the groups that read them. The first are made once a set (a set is
   * pooled by size), under the same out-of-memory guard as the rest of it.
   * Over the sea it is nothing.
   */
  async _ensureCityTargets(targets, stride) {
    if (!this.surfaceGraph) return;
    const { w, h } = targets;
    if (!targets.surface) {
      const made = await guardAllocation(
        this.device, `${w}x${h} surface target`,
        w * h * this.surfaceGraph.bytesPerPixel,
        () => this.surfaceGraph.makeTargets(w, h));
      // Another caller may have made the set during the await: keep the first,
      // retire this one once the GPU is done with any frame that reads it.
      if (targets.surface) {
        for (const tex of made.textures) retireAfterSubmittedWork(this.device, tex);
      } else {
        targets.surface = made;
      }
    }
    if (targets.clouds?.stride === stride) return;
    if (targets.clouds) retireAfterSubmittedWork(this.device, targets.clouds.texture);
    const size = [Math.ceil(w / stride), Math.ceil(h / stride)];
    const texture = this.device.createTexture({
      label: `soar-clouds-${size[0]}x${size[1]}`, size,
      format: CLOUD_LAYER_FORMAT,
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    const view = texture.createView();
    const { views } = targets.surface;
    const { underCloudsLayout, overCloudsLayout } = this._programs.city;
    const group = (label, layout, read) => this.device.createBindGroup({
      label, layout,
      entries: Object.entries(read).map(([binding, resource]) => ({
        binding: Number(binding), resource })) });
    targets.clouds = {
      stride, texture, view,
      under: group("soar-under-clouds", underCloudsLayout, { 0: views.surface }),
      over: group("soar-over-clouds", overCloudsLayout,
                  { 0: views.surface, 2: views.veil, 7: view }),
    };
  },

  /** `screen`'s sample over the city into `colorAttachments`, by `pipelines`
   *  (Programs.cityPipelines) on `targets` (_ensureCityTargets). With `meter`
   *  from the exposure meter's uniform block and parameters. */
  _encodeCity(encoder, targets, screen, pipelines, colorAttachments,
              { meter = false } = {}) {
    const passes = pipelines.slice(0, -2);
    const [march, picture] = pipelines.slice(-2);
    const { surface, clouds } = targets;
    this.surfaceGraph.encode(encoder, meter ? screen.meterScene : screen.frameScene,
                             this.blockTable.group, passes, surface);
    screen.encode(encoder, [{ view: clouds.view, loadOp: "clear", storeOp: "store",
                              clearValue: { r: 0, g: 0, b: 0, a: 0 } }],
                  march, { meter, reads: clouds.under });
    screen.encode(encoder, colorAttachments, picture, { meter, reads: clouds.over });
  },
};
