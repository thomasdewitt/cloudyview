// The layout of a uniform struct, read from the shader that declares it: the
// twin of cloudyview/soar/structs.py, whose head says what it reads and why.
//
//   const LM = structLayout(source, "LmParams");
//   const block = LM.pack({ seed: 7, step: 12.5, cell_dims: [160, 160, 35] });

"use strict";

const VIEWS = { f32: Float32Array, u32: Uint32Array, i32: Int32Array };
const RANGE = { u32: [0, 4294967295], i32: [-2147483648, 2147483647] };

export class Layout {
  /** `members`: name -> { word, count, kind }; `nbytes` the struct's size. */
  constructor(name, members, nbytes) {
    this.name = name;
    this.members = members;
    this.nbytes = nbytes;
  }

  /** The block, a Float32Array, with `values` in their members and zero in
   *  the rest. An unknown name, a wrong number of values, or a value its
   *  member cannot hold throws. */
  pack(values) {
    const block = new Float32Array(this.nbytes / 4);
    this.write(block, values);
    return block;
  }

  /** Write `values` into the members of a block already packed. */
  write(block, values) {
    for (const [name, value] of Object.entries(values)) {
      const m = this.members[name];
      if (!m) {
        throw new Error(`${this.name} has no member "${name}"; it has ` +
                        Object.keys(this.members).join(", "));
      }
      const given = typeof value === "number" || typeof value === "boolean"
        ? [Number(value)] : Array.from(value ?? [], Number);
      const fits = (v) => (m.kind === "f32" ? !Number.isNaN(v)
        : Number.isInteger(v) && v >= RANGE[m.kind][0] && v <= RANGE[m.kind][1]);
      if (given.length !== m.count || !given.every(fits)) {
        throw new Error(`${this.name}.${name} holds ${m.count} ${m.kind}; ` +
                        `got ${value}`);
      }
      new VIEWS[m.kind](block.buffer, block.byteOffset, block.length).set(given, m.word);
    }
  }

  /** A member of a packed block: a number, or an array of them. */
  read(block, name) {
    const m = this.members[name];
    if (!m) throw new Error(`${this.name} has no member "${name}"`);
    const words = new VIEWS[m.kind](block.buffer, block.byteOffset, block.length);
    return m.count === 1 ? words[m.word]
      : Array.from(words.subarray(m.word, m.word + m.count));
  }
}

/** The layout of struct `name` as `source` declares it. */
export function structLayout(source, name) {
  const text = source.replace(/\/\/[^\n]*|\/\*[\s\S]*?\*\//g, " ");
  const found = [...text.matchAll(new RegExp(`\\bstruct\\s+${name}\\s*\\{([^}]*)\\}`, "g"))];
  if (found.length !== 1) {
    throw new Error(`struct ${name} is declared ${found.length} times`);
  }
  const members = {};
  let at = 0;
  for (const piece of found[0][1].split(",").map((p) => p.trim()).filter(Boolean)) {
    const m = piece.match(/^(\w+)\s*:\s*(\w+)\s*(?:<\s*(\w+)\s*>)?$/);
    let count = 0;
    let kind = null;
    if (m && m[2] in VIEWS && m[3] === undefined) {
      [count, kind] = [1, m[2]];
    } else if (m && /^vec[234]$/.test(m[2]) && m[3] in VIEWS) {
      [count, kind] = [Number(m[2][3]), m[3]];
    } else {
      throw new Error(`struct ${name}: cannot place "${piece}"`);
    }
    const align = count === 1 ? 1 : count === 2 ? 2 : 4;
    at = Math.ceil(at / align) * align;
    members[m[1]] = { word: at, count, kind };
    at += count;
  }
  return new Layout(name, members, Math.ceil(at / 4) * 16);
}
