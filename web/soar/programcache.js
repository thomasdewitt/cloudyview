// Programs are compiled once for a graphics device and kept. What a program
// is specialized for is the form of the field (lightbake.js fieldForm), not
// the field, so another light, another tiling and back, or the next field of
// the same form compiles nothing; and what the first picture of a field needs
// can be compiled while the field is still on its way (marchwarm.js).

"use strict";

const KEPT = new WeakMap();

/** make()'s promise, kept for `device` under `key`: the same one for whoever
 *  asks again. One that failed is made again, and says so again. */
export function once(device, key, make) {
  if (!KEPT.has(device)) KEPT.set(device, new Map());
  const kept = KEPT.get(device);
  if (!kept.has(key)) {
    const made = make();
    kept.set(key, made);
    made.catch(() => kept.delete(key));
  }
  return kept.get(key);
}

/** A form of field as a key. */
export const formKey = ({ periodic, nested, uneven, bricks }) =>
  `${periodic}|${nested}|${uneven}|${bricks}`;
