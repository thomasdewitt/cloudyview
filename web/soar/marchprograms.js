// The programs of witness's march (shader/lightmarch) on a graphics device:
// what LightMarcher (lightmarch.js) fills its grids with, and the march on
// screen by variant. They are specialized for the form of the field and for
// nothing else of it, so they are kept (programcache.js).

"use strict";

import { witnessLayouts } from "./lightbake.js";
import { formKey, once } from "./programcache.js";
import { formSwitches, specializeShader } from "./shader.js";

/**
 * The march's programs and their layouts for fields of `form` (fieldForm), kept
 * for the device (programcache.js): what a LightMarcher takes for its own, and
 * `_screens`, the pipelines of the march on screen by variant (screenPipeline).
 */
export function marchPrograms(device, form, source) {
  return once(device, `march|${formKey(form)}`, () => compile(device, form, source));
}

async function compile(d, form, source) {
  const p = { screenLayout: screenLayoutOf(d), cloudsLayout: screenLayoutOf(d, { sea: false }),
              _screens: { device: d, form, source, held: new Map() } };
  const layouts = witnessLayouts(d);
  const moduleOf = (directTau) => d.createShaderModule({
    label: "lightmarch",
    code: specializeShader(source, { ...formSwitches(form), directTau }),
  });
  const module = moduleOf(false);
  const vis = GPUShaderStage.COMPUTE;
  const entry = (binding, kind) => ({ binding, visibility: vis, ...kind });
  const uni = { buffer: { type: "uniform" } };
  const ro = { buffer: { type: "read-only-storage" } };
  const rw = { buffer: { type: "storage" } };
  const tex3d = { texture: { sampleType: "float", viewDimension: "3d" } };
  const hops = { texture: { sampleType: "uint", viewDimension: "3d" } };
  const samp = { sampler: { type: "filtering" } };
  const store = { storageTexture: { access: "write-only", format: "rgba16float",
                                    viewDimension: "3d" } };
  // What lm_ray reads (marchEntries), then what each program writes.
  const ray = [
    entry(0, uni), entry(1, tex3d), entry(2, samp), entry(3, ro), entry(4, hops),
    entry(5, { texture: { sampleType: "float", viewDimension: "2d" } }),
    entry(6, samp), entry(10, ro), entry(11, tex3d),
    entry(12, samp), entry(13, tex3d), entry(14, samp), entry(15, rw), entry(19, tex3d)];
  p.layout = d.createBindGroupLayout({ label: "lm_pixel", entries: [
    ...ray, entry(7, rw), entry(17, tex3d)] });
  p.seaSkyLayout = d.createBindGroupLayout({ label: "lm_sea_sky_fill",
                                             entries: [...ray, entry(18, store)] });
  p.evenLayout = d.createBindGroupLayout({ label: "lm_even", entries: [
    entry(0, uni), entry(1, tex3d), entry(8, store), entry(15, rw)] });
  p.tauLayout = d.createBindGroupLayout({ label: "lm_tau", entries: [
    entry(0, uni), entry(4, hops), entry(9, rw), entry(15, rw)] });
  p.upLayout = d.createBindGroupLayout({ label: "lm_up_fill", entries: [
    entry(0, uni), entry(11, tex3d), entry(12, samp), entry(15, rw),
    entry(16, { storageTexture: { access: "write-only", format: "rgba16float",
                                  viewDimension: "2d" } })] });
  const pipeline = (entryPoint, lay, from = module) => d.createComputePipelineAsync({
    label: entryPoint,
    layout: d.createPipelineLayout({
      bindGroupLayouts: [layouts.scene, layouts.empty, lay] }),
    compute: { module: from, entryPoint },
  });
  // Only an offscreen picture (LightMarcher.render) is marched by it, so it is
  // compiled for the first one; and for the first that marches to the sun from
  // every point (`directTau`, DIRECT_TAU), another.
  p.pixelPipeline = (directTau = false) => once(
    d, `lm_pixel|${formKey(form)}${directTau ? "|directTau" : ""}`,
    () => pipeline("lm_pixel", p.layout, directTau ? moduleOf(true) : module));
  [p.evenPipeline, p.tauPipeline, p.linesPipeline, p.upPipeline,
   p.seaSkyPipeline] = await Promise.all([
    pipeline("lm_even", p.evenLayout), pipeline("lm_tau", p.tauLayout),
    pipeline("lm_tau_lines", p.tauLayout), pipeline("lm_up_fill", p.upLayout),
    pipeline("lm_sea_sky_fill", p.seaSkyLayout)]);
  return p;
}

/** lm_screen's group 2: lm_pixel's, seen from the fragment stage, without its
 *  output (binding 7). The march over the night city reads the same but for the
 *  sea's table (`sea` false), which its stage has no room to carry unread: a
 *  stage may have 16 sampled textures, and with it that one has them all. */
export function screenLayoutOf(device, { sea = true } = {}) {
  const vis = GPUShaderStage.FRAGMENT;
  const entry = (binding, kind) => ({ binding, visibility: vis, ...kind });
  const tex3d = { texture: { sampleType: "float", viewDimension: "3d" } };
  const hops = { texture: { sampleType: "uint", viewDimension: "3d" } };
  const samp = { sampler: { type: "filtering" } };
  const ro = { buffer: { type: "read-only-storage" } };
  return device.createBindGroupLayout({
    label: "lm_screen", entries: [
      entry(0, { buffer: { type: "uniform" } }), entry(1, tex3d), entry(2, samp),
      entry(3, ro), entry(4, hops),
      entry(5, { texture: { sampleType: "float", viewDimension: "2d" } }),
      entry(6, samp), entry(10, ro), entry(11, tex3d), entry(12, samp),
      entry(13, tex3d), entry(14, samp),
      entry(15, { buffer: { type: "storage" } }), entry(19, tex3d),
      ...(sea ? [entry(17, tex3d)] : [])] });
}

/** LightMarcher.screenPipeline's work, for marchPrograms' `programs`. */
export function screenPipeline({ _screens, screenLayout }, { toneMap, guide, formats }) {
  const { device, form, source, held } = _screens;
  const key = `${toneMap}|${guide}|${formats.join("+")}`;
  const had = held.get(key);
  if (had) {
    if (had.error) throw had.error;
    return had.pipeline ?? had.promise;
  }
  const layouts = witnessLayouts(device);
  const module = device.createShaderModule({
    label: `lm_screen(${key})`,
    code: specializeShader(source, { ...formSwitches(form), toneMap, motionGuide: guide }),
  });
  const entry = { pipeline: null, promise: null, error: null };
  entry.promise = device.createRenderPipelineAsync({
    label: `lm_screen(${key})`,
    layout: device.createPipelineLayout({
      bindGroupLayouts: [layouts.scene, layouts.empty, screenLayout] }),
    vertex: { module, entryPoint: "vs_main" },
    fragment: { module, entryPoint: "lm_screen",
                targets: formats.map((format) => ({ format })) },
    primitive: { topology: "triangle-list" },
  }).then((pipeline) => {
    entry.pipeline = pipeline;
    return pipeline;
  }, (err) => {
    entry.error = new Error(`witness's march on screen (${key}) failed to ` +
                            `build: ${err?.message || err}`);
    console.error(`soar: ${entry.error.message}`);
    throw entry.error;
  });
  held.set(key, entry);
  return entry.promise;
}
