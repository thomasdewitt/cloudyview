/**
 * What a render leaves before the camera's settings are chosen: the light of
 * every pixel, on the card, from which a picture is made (`develop`) at an
 * exposure, white point, contrast and gamma, again for every change of them.
 *
 * behold gives the light itself (`put`). glimpse and witness average their
 * samples as they are shown, through the tone curve, so theirs is held
 * through one too (`take`): the camera's as the render began, but for the white
 * point that clips nothing away (tonemap.wgsl HELD_WHITE_POINT) and no
 * contrast. Undoing it gives the light back (tone_unmap there).
 */

"use strict";

import * as K from "./constants.js";
import { Readback, createOfflineTarget } from "./capture.js";
import { DITHER_WGSL } from "./renderer/present.js";

const numbers = ({ exposure, gamma, whitePoint, contrast }) =>
  [exposure, gamma, whitePoint, contrast];

/** The shader, from { tone, negative }: the texts of tonemap.wgsl and
 *  negative.wgsl. */
export const negativeShader = ({ tone, negative }) =>
  `${DITHER_WGSL}\n${tone}\n${negative}`;

export class Negative {
  /** `sources` as negativeShader takes them. `linear` where the light itself will be put. */
  static async create(device, sources, size, { linear = false } = {}) {
    const module = device.createShaderModule({
      label: "negative",
      code: negativeShader(sources),
    });
    const layout = device.createBindGroupLayout({
      label: "negative",
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: {} },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT,
          texture: { sampleType: "unfilterable-float" } },
      ],
    });
    const format = linear ? "rgba32float" : "rgba16float";
    const pipeline = (entryPoint, target) => device.createRenderPipelineAsync({
      label: `negative ${entryPoint}`,
      layout: device.createPipelineLayout({ bindGroupLayouts: [layout] }),
      vertex: { module, entryPoint: "vs_main" },
      fragment: { module, entryPoint, targets: [{ format: target }] },
    });
    const target = createOfflineTarget(device, size, "negative-picture");
    const [take, develop] = await Promise.all([
      linear ? null : pipeline("fs_take", format),
      pipeline("fs_develop", target.format)]);
    return new Negative({ device, size, format, linear, layout, target, take, develop });
  }

  constructor({ device, size, format, linear, layout, target, take, develop }) {
    this.device = device;
    this.size = size;
    this.format = format;
    this.linear = linear;
    this._layout = layout;
    this._target = target;
    this._takePipeline = take;
    this._developPipeline = develop;
    this._held = device.createTexture({
      label: "negative", size, format,
      usage: GPUTextureUsage.TEXTURE_BINDING |
             (linear ? GPUTextureUsage.COPY_DST : GPUTextureUsage.RENDER_ATTACHMENT),
    });
    /** The curve the light is held through, as `develop` takes a camera. */
    this.curve = null;
    this._uniforms = device.createBuffer({
      label: "negative", size: 48,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this._readback = new Readback(device, size);
  }

  /** `view` (packUniforms') as its samples are to be averaged for `take`:
   *  through `curve`, which this sets. */
  hold(view) {
    this.curve = { exposure: view.exposure, gamma: view.toneMapGamma,
                   whitePoint: K.HELD_WHITE_POINT, contrast: 1.0 };
    return { ...view, toneMapWhitePoint: this.curve.whitePoint,
             contrast: this.curve.contrast };
  }

  /** Hold what `source` does, a texture of this size averaged from samples of
   *  a view `hold` gave, and what `draw(encoder, view, format)` lays over it,
   *  drawn through the same `curve`: the camera's settings are then its too. */
  take(source, draw = null) {
    const encoder = this.device.createCommandEncoder({ label: "negative-take" });
    const view = this._held.createView();
    this._pass(encoder, this._takePipeline, source, view);
    draw?.(encoder, view, this.format);
    this.device.queue.submit([encoder.finish()]);
  }

  /** Hold the light `rgb`, three numbers a pixel, in units of a sunlit white
   *  wall's times `scale` (one for each channel). */
  put(rgb, scale) {
    const [w, h] = this.size;
    const rgba = new Float32Array(w * h * 4);
    for (let i = 0, o = 0; o < rgba.length; i += 3, o += 4) {
      rgba[o] = rgb[i] * scale[0];
      rgba[o + 1] = rgb[i + 1] * scale[1];
      rgba[o + 2] = rgb[i + 2] * scale[2];
    }
    this.device.queue.writeTexture(
      { texture: this._held }, rgba, { bytesPerRow: w * 16 }, [w, h]);
    this.curve = { exposure: 1.0, gamma: 1.0, whitePoint: 1.0, contrast: 1.0 };
  }

  /** The picture at the camera's settings { exposure, gamma, whitePoint,
   *  contrast }, an ImageData, with what `over(encoder, view, format)` lays on
   *  it. One at a time. */
  async develop(camera, over = null) {
    if (!this.curve) throw new Error("nothing is held to develop");
    this.device.queue.writeBuffer(this._uniforms, 0, new Float32Array([
      ...numbers(this.curve), ...numbers(camera), this.linear ? 1.0 : 0.0, 0, 0, 0]));
    const encoder = this.device.createCommandEncoder({ label: "negative-develop" });
    const { view, format, texture } = this._target;
    this._pass(encoder, this._developPipeline, this._held, view);
    over?.(encoder, view, format);
    this.device.queue.submit([encoder.finish()]);
    return this._readback.read(texture);
  }

  _pass(encoder, pipeline, source, view) {
    const pass = encoder.beginRenderPass({
      colorAttachments: [{ view, loadOp: "clear", storeOp: "store" }] });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, this.device.createBindGroup({
      layout: this._layout,
      entries: [{ binding: 0, resource: { buffer: this._uniforms } },
                { binding: 1, resource: source.createView() }],
    }));
    pass.draw(3);
    pass.end();
  }

  destroy() {
    this._held.destroy();
    this._target.texture.destroy();
    this._uniforms.destroy();
    this._readback.destroy();
  }
}
