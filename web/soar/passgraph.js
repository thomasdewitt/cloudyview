// The passes a surface is drawn in, as shader/manifest.json lists them.
//
// A surface that is traced before the march (the night city) declares there
// its `targets` (textures of the picture's size) and its `passes`: what each
// reads at group 1, what it writes, and its draws, each a fragment entry of
// the surface's module over the whole picture. This module makes the textures
// and says what each pipeline is, and encodes the passes; the renderer
// compiles the pipelines with its own cache. cloudyview/soar/passgraph.py is
// the Python host's twin, over the same list.
//
// A pass with a `depth` target draws against it in one of two ways:
//
// - "test": "always" or "nearer". The shader writes the depth, and a
//   fragment stands if it is nearer than what is there (or always).
// - "class": k. The draw touches only the pixels whose stored depth is
//   k / 16: the viewport's depth range is closed on that value, so every
//   fragment of the draw has it exactly, and the test is "equal" against a
//   depth the pass does not write. The GPU then drops the other pixels before
//   the shader runs, which is what lets each class of surface have a small
//   shader of its own.
//
// A target listed `over` another takes the other's texture: by the time it is
// written nothing reads the other any more.

"use strict";

const CLASS_STEP = 1 / 16;
const COMPARE = { always: "always", nearer: "less" };
const BYTES = { rgba32uint: 16, rgba32float: 16, rgba16float: 8,
                depth32float: 4 };

export class PassGraph {
  /** `surface`'s passes, from its manifest entry's { targets, passes }.
   *  `sceneLayout` is group 0's, and `tableLayout` group 2's: what the
   *  surface has worked out once (blocktable.js). */
  constructor(device, surface, { targets, passes }, sceneLayout,
              tableLayout) {
    this.device = device;
    this.label = `soar-${surface}`;
    this.targets = targets;
    this.passes = passes;
    this._layouts = passes.map((p) => device.createBindGroupLayout({
      label: `${this.label}-${p.name}`,
      entries: Object.entries(p.reads).map(([binding, t]) => ({
        binding: Number(binding), visibility: GPUShaderStage.FRAGMENT,
        texture: {
          sampleType: targets[t].format.endsWith("uint")
            ? "uint" : "unfilterable-float",
          viewDimension: "2d" },
      })),
    }));
    /** Every draw, in the order they are drawn, as what its pipeline is:
     *  { entry, formats, layout, depthStencil }. encode() takes the
     *  pipelines in this order. */
    this.draws = passes.flatMap((p, k) => {
      const layout = device.createPipelineLayout({
        label: `${this.label}-${p.name}`,
        bindGroupLayouts: [sceneLayout, this._layouts[k], tableLayout] });
      const formats = p.writes.map((t) => targets[t].format);
      return p.draws.map((d) => ({
        entry: d.entry, formats, layout,
        depthStencil: this._depthStencil(p, d) }));
    });
  }

  _depthStencil(p, d) {
    if (!p.depth) return undefined;
    const byClass = "class" in d;
    return { format: this.targets[p.depth].format,
             depthWriteEnabled: !byClass,
             depthCompare: byClass ? "equal" : COMPARE[d.test] };
  }

  /** The bytes a pixel of the targets takes. */
  get bytesPerPixel() {
    return Object.values(this.targets).reduce(
      (sum, t) => sum + (t.over ? 0 : BYTES[t.format]), 0);
  }

  /** The textures for a picture of w by h: { textures (each once),
   *  views (by target name), groups (each pass's group 1) }. */
  makeTargets(w, h) {
    const textures = [];
    const views = {};
    for (const [name, spec] of Object.entries(this.targets)) {
      if (spec.over) {
        views[name] = views[spec.over];
        continue;
      }
      const tex = this.device.createTexture({
        label: `${this.label}-${name}-${w}x${h}`, size: [w, h],
        format: spec.format,
        usage: GPUTextureUsage.RENDER_ATTACHMENT
             | GPUTextureUsage.TEXTURE_BINDING,
      });
      textures.push(tex);
      views[name] = tex.createView();
    }
    const groups = this.passes.map((p, k) => this.device.createBindGroup({
      label: `${this.label}-${p.name}`, layout: this._layouts[k],
      entries: Object.entries(p.reads).map(([binding, t]) => ({
        binding: Number(binding), resource: views[t] })),
    }));
    return { w, h, textures, views, groups };
  }

  /** Every pass, over the whole picture, into `set` (makeTargets').
   *  `pipelines` in the order of `draws`. */
  encode(encoder, sceneGroup, tableGroup, pipelines, set) {
    let n = 0;
    this.passes.forEach((p, k) => {
      const desc = {
        label: `${this.label}-${p.name}`,
        colorAttachments: p.writes.map((t) => {
          const [r, g, b, a] = this.targets[t].clear;
          return { view: set.views[t], loadOp: "clear", storeOp: "store",
                   clearValue: { r, g, b, a } };
        }),
      };
      if (p.depth) {
        const view = set.views[p.depth];
        desc.depthStencilAttachment = p.draws.some((d) => "class" in d)
          ? { view, depthReadOnly: true }
          : { view, depthLoadOp: "clear", depthStoreOp: "store",
              depthClearValue: this.targets[p.depth].clear };
      }
      const pass = encoder.beginRenderPass(desc);
      pass.setBindGroup(0, sceneGroup);
      pass.setBindGroup(1, set.groups[k]);
      pass.setBindGroup(2, tableGroup);
      for (const d of p.draws) {
        pass.setPipeline(pipelines[n++]);
        const z = "class" in d ? CLASS_STEP * d.class : null;
        pass.setViewport(0, 0, set.w, set.h, z ?? 0, z ?? 1);
        pass.draw(3);
      }
      pass.end();
    });
  }
}
