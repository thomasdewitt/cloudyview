// What a field's first picture by witness's march waits for that does not
// depend on what is in the field: the programs, which its form alone decides
// (lightbake.js fieldForm), and the tables of the air's phase functions. Begun
// as soon as the form is known, it is done by the time the field has been
// downloaded, and whoever needs a part of it afterwards finds it made.

"use strict";

import { DEFAULT_RELATIVE_HUMIDITY } from "./behold.js";
import { brickBuilder } from "./bricks.js";
import { witnessAir } from "./lightbake.js";
import { airKernels } from "./lightmarch.js";
import { marchPrograms, screenPipeline } from "./marchprograms.js";
import { quickPrograms } from "./quicklight.js";
import { browserTurn, loadMarchShaders } from "./witnessscreen.js";

/** Compile for fields of `form`, with the pipelines of `screens`
 *  (LightMarcher.screenPipeline's argument) to draw them. */
export async function warmMarch(device, form, screens) {
  const sources = await loadMarchShaders();
  const march = marchPrograms(device, form, sources.march);
  const compiled = [
    march, quickPrograms(device, form, sources.quick),
    brickBuilder(device, sources.bricks, { periodic: form.periodic }),
    ...screens.map(async (s) => screenPipeline(await march, s))];
  // The tables are the page's own work, a tenth of a second each.
  const { haze_g: hazeG } = witnessAir({ hazeDry: 0, relativeHumidity: DEFAULT_RELATIVE_HUMIDITY });
  for (const make of airKernels(hazeG)) {
    await browserTurn();
    make();
  }
  await Promise.all(compiled);
}
