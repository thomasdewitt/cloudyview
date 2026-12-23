// Viewer methods (ice). Ice-detection mode and the dart-tip condensate
// readout.

"use strict";

import * as K from "../constants.js";
import { loadDemoShares } from "../scene.js";
import { retireAfterSubmittedWork } from "../gpu.js";
import { rainWaterGm3, rhoAirAt } from "../optical.js";
import { fromHalf } from "../half.js";
import { coordZ, uneven } from "../levels.js";

export const ice = {
  /**
   * Read `scene`'s shares of ice and rain and attach them, unless they are there
   * already. The read takes seconds and the menu is right there, so the field
   * can change under it: the shares belong to the scene they were read from and
   * to no other — attaching them to whatever is loaded when they land would
   * tint one field by another's ice — so the texture is given back if the
   * scene is no longer the one being flown. Throws when the read fails.
   * `progress(message, done)` hears how it goes. Used by ice detection and
   * by all that lights the field or traces it.
   */
  async readShares(scene, progress, { wanted = () => this.scene === scene } = {}) {
    if (!scene.sharesUnread) return;
    if (this._iceLoadingFor === scene) {
      throw new Error("the ice and rain are already being read; wait for it");
    }
    this._iceLoadingFor = scene;
    try {
      // A demo's ice and rain files keep their gzip trailers beside the
      // volume's, for checking a lighting against them (lightfile.js requireDemo).
      const options = {
        progress,
        onTrailer: (what, trailer) => {
          if (scene.demoTrailers) scene.demoTrailers[what] = trailer;
        },
      };
      // Two sources, one shape of load: a demo's shares are prebaked files
      // beside its volume, a file's are a second pass over the NetCDF.
      // The demo path deliberately does not import ./ingest — a baked
      // field needs no HDF5 reader, and pulling one in would be megabytes
      // of wasm to tint a volume that is already quantized.
      const texture = scene.sharesSource.kind === "demo"
        ? await loadDemoShares(this.device, scene.sharesSource, options)
        : await (await import("../ingest/index.js"))
            .loadSharesVolume(this.device, scene.sharesSource, options);
      // Fenced: the upload's writes for this texture may still be queued,
      // and destroying under them crashes GPU processes rather than
      // raising (see gpu.retireAfterSubmittedWork).
      if (!wanted()) {
        retireAfterSubmittedWork(this.device, texture);
        return;
      }
      scene.attachShares(texture);
    } finally {
      // Only this request's own claim is released. A read that outlived its
      // field must not clear the flag a later scene's read set.
      if (this._iceLoadingFor === scene) this._iceLoadingFor = null;
    }
  },

  /**
   * I: ice-detection mode — false-color ice fraction (liquid red to ice cyan,
   * alien green sky) plus the dart-tip condensate readout.
   *
   * The first activation for a field reads its ice fraction, which is a
   * second pass over the file and a second volume, a sixteenth of the first's
   * bytes (one byte per 2 x 2 x 2 voxels against two per voxel). That is why
   * nothing happens until somebody asks: a flight that never presses I pays
   * none of it. The mode comes on when the volume is there and not
   * before — a half-uploaded fraction would paint the unread part liquid-red,
   * which is a picture rather than a wait. Every toggle after that is
   * immediate.
   */
  async toggleIceMode() {
    if (this.iceModeOn) {                 // off is always free
      this.disableIceMode();
      this.ui.say("Ice detection off.", 4);
      return;
    }
    // The read in flight is for this scene: the toast is already saying so.
    // Before the token is taken, so a second press does not cancel the
    // activation the first one is waiting for.
    if (this._iceLoadingFor === this.scene) return;
    // Taken before the await so that anything which cancels the activation
    // while the volume is being read — disableIceMode — is seen below.
    const request = ++this._iceRequest;
    // No scene at all — the gap while a load is in flight. Nothing to say
    // about ice that does not exist yet, and no scene to read iceNote from.
    if (!this.scene) return;
    if (!this.scene.hasIce) {
      this.ui.say(this.scene.iceNote, 6);
      return;
    }
    const scene = this.scene;
    if (this.scene.sharesUnread) {
      try {
        await this.readShares(
          scene, (message, done) => this._sayShare(message, done));
      } catch (err) {
        this.ui.say(
          `The ice fraction could not be read: ${err.message}`, 8);
        return;
      }
      if (this.scene !== scene) return;
    }
    // The activation can be cancelled while the volume is read: leaving
    // research mode does that. The volume
    // is kept (it was paid for and belongs to this scene); the mode does not
    // come on behind a menu that cannot turn it off again.
    if (request !== this._iceRequest) return;
    this.iceModeOn = true;
    this.renderer.iceMode = true;
    this._syncIceReadout();
    this.ui.say("Ice detection on: liquid is red, ice is cyan", 4);
    this._wake("iceMode");
  },

  /**
   * Turn ice detection off and cancel any activation still waiting on a read.
   *
   * Called by the toggle, and by ui.setMode when the mode being entered has
   * no ice control. Says nothing.
   */
  disableIceMode() {
    this._iceRequest += 1;         // discards a pending activation
    if (!this.iceModeOn) return;
    this.iceModeOn = false;
    this.renderer.iceMode = false;
    this._syncIceReadout();
    this._wake("iceMode");
  },

  _iceReadoutEl() {
    return document.getElementById("ice-readout");
  },

  _syncIceReadout() {
    // Hidden until a probe finds condensate: the readout only shows while
    // the flyer is actually inside cloud (see _setIceReadout).
    const el = this._iceReadoutEl();
    if (el) el.hidden = true;
  },

  /**
   * Rate-limited dart-tip probe: two texels — extinction and the shares —
   * read back from the resident volumes at the flyer's position and inverted
   * through the extinction prefactors to mixing ratios. Nearest voxel, on
   * the shader's own world-to-grid map: along z, the level nearest the
   * flyer at the levels' own heights where they are uneven (levels.js).
   */
  _iceTick(now) {
    if (!this.iceModeOn || this._iceProbePending || this._capturing) return;
    if (now - this._iceProbeAt < 200) return;
    const scene = this.scene;
    if (!scene?.sharesTexture) return;
    const [nx, ny, nz] = scene.shape;
    // The ice holds one value per `per` voxels along each axis, counted
    // from the field's origin (cloudyview/ice_share.py): per = ceil(voxels
    // / values), as ice.wgsl kinds_at takes it. Texture is (w=z, h=y, d=x).
    const ice = scene.sharesTexture;
    const iceDims = [ice.depthOrArrayLayers, ice.height, ice.width];
    const per = [nx, ny, nz].map((n, a) => Math.ceil(n / iceDims[a]));
    // The 2-texel copies need the room, in both fields.
    if (nz < 2 || iceDims[2] < 2) return;

    const p = this.flyer && this.flyerEnabled
      ? this.flyer.position : this.camera.position;
    const { bmin, bmax } = scene;
    const frac = (v, i) => (v - bmin[i]) / (bmax[i] - bmin[i]);
    let gx = frac(p[0], 0), gy = frac(p[1], 1);
    const gz = frac(p[2], 2);
    if (this.renderer.periodic) {
      gx -= Math.floor(gx); gy -= Math.floor(gy);
    }
    const outside = gx < 0 || gx >= 1 || gy < 0 || gy >= 1
                 || gz < 0 || gz >= 1;
    this._iceProbeAt = now;
    if (outside) { this._setIceReadout(0.0, 0.0); return; }

    const ix = Math.min(nx - 1, Math.floor(gx * nx));
    const iy = Math.min(ny - 1, Math.floor(gy * ny));
    let iz = Math.min(nz - 1, Math.floor(gz * nz));
    let zCentre = bmin[2] + (iz + 0.5) * (bmax[2] - bmin[2]) / nz;
    if (uneven(scene.zLevels)) {
      iz = Math.min(nz - 1, Math.max(0, Math.round(
        coordZ(scene.zLevels, p[2]))));
      zCentre = scene.zLevels[iz];
    }
    // Where the voxel is stored; nowhere, when its brick holds no cloud.
    const pair = scene.store.texelPair([ix, iy, iz]);
    if (!pair) { this._setIceReadout(0.0, 0.0); return; }
    const jz = Math.floor(iz / per[2]);    // 4-byte copies want 2 texels
    const jz0 = Math.min(jz, iceDims[2] - 2);

    this._iceProbeBuf ??= this.device.createBuffer({
      label: "soar-ice-probe",
      size: 16,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    const enc = this.device.createCommandEncoder({ label: "ice-probe" });
    enc.copyTextureToBuffer(
      { texture: scene.store.texture, origin: pair.origin },
      { buffer: this._iceProbeBuf, offset: 0 }, [2, 1, 1]);
    enc.copyTextureToBuffer(
      { texture: ice, origin: { x: jz0, y: Math.floor(iy / per[1]),
                                z: Math.floor(ix / per[0]) } },
      { buffer: this._iceProbeBuf, offset: 8 }, [2, 1, 1]);
    this.device.queue.submit([enc.finish()]);

    this._iceProbePending = true;
    this._iceProbeBuf.mapAsync(GPUMapMode.READ).then(() => {
      const raw = this._iceProbeBuf.getMappedRange().slice(0);
      this._iceProbeBuf.unmap();
      this._iceProbePending = false;
      // Two texels of each texture, in the two formats they are stored in:
      // fp16 extinction from byte 0, uint8 shares from byte 8, the ice's and,
      // with rain, the rain's after it. They come back through the same 1/255
      // the write quantized with, so the readout is what the shader is sampling
      // rather than what the file said.
      const sigma = fromHalf(new Uint16Array(raw, 0, 2)[pair.at]);
      const channels = scene.hasRain ? 2 : 1;
      const share = new Uint8Array(raw, 8 + channels * (jz - jz0), channels);
      const f = share[0] / 255.0, r = (share[1] ?? 0) / 255.0;
      // sigma = (P_liq * lwc + P_ice * iwc) * rho_air + the rain's.
      const rho = rhoAirAt(zCentre);
      const iwc = f * sigma / (K.SIGMA_ICE_PREFACTOR * rho);
      const lwc = (1.0 - f - r) * sigma / (K.SIGMA_LIQUID_PREFACTOR * rho);
      this._setIceReadout(iwc, lwc, rainWaterGm3(r * sigma) / rho);
    }).catch(() => { this._iceProbePending = false; });
  },

  _setIceReadout(iwcGkg, lwcGkg, rwcGkg = 0.0) {
    const el = this._iceReadoutEl();
    if (!el) return;
    // Only while inside cloud: every value rounding to zero (clear air, or
    // outside the domain) hides the readout rather than reporting nothing.
    // A non-finite value still shows — NaN condensate is worth seeing.
    const seen = (v) => !Number.isFinite(v) || Math.abs(v) >= 5e-4;
    const show = this.iceModeOn && [iwcGkg, lwcGkg, rwcGkg].some(seen);
    el.hidden = !show;
    if (!show) return;
    const where = this.flyer && this.flyerEnabled
      ? (this.flyerKind === "bird" ? "At the beak" : "At dart tip") : "Here";
    const fmt = (v) => (Number.isFinite(v)
      ? (Math.abs(v) < 5e-4 ? "0.000" : v.toFixed(3)) : "?");
    el.textContent =
      `${where}: ${fmt(iwcGkg)} g/kg ice, ${fmt(lwcGkg)} g/kg liquid` +
      (this.scene.hasRain ? `, ${fmt(rwcGkg)} g/kg rain` : "");
  },
};
