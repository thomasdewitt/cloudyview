// What a load asks of the reader (UI methods): which group, variable, step,
// axis, unit or spacing; and the message panel. viewer/load.js _ask opens
// them, and ingest/strings.js has their words.

"use strict";

import { T } from "../ingest/strings.js";
import { LEVEL_NUMBERS } from "../levels.js";
import { el, item, segmented } from "./widgets.js";

export const questionPanels = {
  /** Which of several groups in one file to open, and whether to nest. */
  _panel_groups({ groups, pairs, filename, onPick, onPickPair, onCancel }) {
    const m = this.menu;
    m.append(this._header(T.kicker, T.groupsTitle));
    m.append(el("div", "row", filename));
    if (pairs.length) {
      m.append(el("div", "row", T.groupsNestable));
      for (const [outer, inner] of pairs) {
        m.append(item(T.groupsNestRow(outer, inner), T.groupsNestNote,
                      () => onPickPair([outer, inner])));
      }
      m.append(el("div", "divider"));
      m.append(el("h3", null, T.groupsOrOne));
    }
    for (const g of groups) {
      m.append(item(g || T.groupsRootLabel, null, () => onPick(g)));
    }
    m.append(el("div", "divider"));
    m.append(item(T.back, T.backNote, onCancel));
  },

  /** Condensate units, when the file does not say. */
  _panel_units({ variables, filename, onPick, onCancel }) {
    const m = this.menu;
    m.append(this._header(T.kicker, T.askUnits));
    m.append(el("div", "row", filename));
    m.append(el("div", "row", T.unitsMissing(variables)));
    m.append(item(T.unitsGkg, null, () => onPick("g/kg")));
    m.append(item(T.unitsKgkg, null, () => onPick("kg/kg")));
    m.append(el("div", "divider"));
    m.append(item(T.back, T.backNote, onCancel));
  },

  /**
   * Coordinate units, where a coordinate has none or some nothing
   * recognizes: an answer for each, as x in km beside z in m, or a z that
   * only counts its levels, is ordinary output. x and y are told together
   * until one of them is told apart. Nothing is preselected.
   */
  _panel_coordUnits({ coords, filename, onPick, onCancel }) {
    const m = this.menu;
    m.append(this._header(T.kicker, T.askCoordUnits));
    m.append(el("div", "row", filename));
    const picked = {};
    const chips = [];
    const problem = el("div", "row warn");
    for (const c of coords) {
      m.append(el("div", "row", T.coordUnitsMissing(c)));
      const choice = segmented(
        [[T.coordUnitsM, "m"], [T.coordUnitsKm, "km"],
         [T.coordUnitsLevels, LEVEL_NUMBERS]],
        (v) => v === picked[c.axis],
        (v) => {
          picked[c.axis] = v;
          const twin = { x: "y", y: "x" }[c.axis];
          if (coords.some(({ axis }) => axis === twin)) picked[twin] ??= v;
          for (const other of chips) other.refresh();
          problem.textContent = "";
        });
      chips.push(choice);
      m.append(choice);
    }
    m.append(problem, el("div", "divider"));
    m.append(item(T.coordUnitsConfirm, null, () => {
      const open = coords.filter(({ axis }) => !(axis in picked));
      if (open.length) {
        problem.textContent = T.coordUnitsPick(open.map(({ name }) => name));
        return;
      }
      onPick(picked);
    }));
    m.append(item(T.back, T.backNote, onCancel));
  },

  /**
   * The grid spacing of a regular grid whose file carries no coordinate in
   * meters for some axes — none at all, or degrees, or a level index.
   *
   * One input per axis that needs it, in meters, empty to start: nothing in
   * the file is evidence of the spacing, so nothing is pre-filled. With z,
   * which end the first level is, unselected to start for the same reason —
   * a level index does not say, and a wrong answer renders the field upside
   * down. Continue stays refused until every answer is usable.
   */
  _panel_gridSpacing({ axes, filename, group, onPick, onCancel }) {
    const m = this.menu;
    m.append(this._header(T.kicker, T.askGridSpacing(axes.map(({ axis }) => axis))));
    m.append(el("div", "row", T.source(filename, group)));
    for (const a of axes) {
      m.append(el("div", "row", T.gridSpacingWhy(a.axis, a.dim, a.found)));
    }
    m.append(el("div", "row", T.gridSpacingRegular));
    const inputs = {};
    for (const a of axes) {
      const row = el("div", "row spacing");
      const input = el("input");
      input.type = "number";
      input.min = "0";
      input.step = "any";
      input.inputMode = "decimal";
      // Typing here must not fly the camera or open a panel.
      input.addEventListener("keydown", (e) => e.stopPropagation());
      row.append(el("label", null, T.gridSpacingAxis(a.axis, a.size)), input);
      m.append(row);
      inputs[a.axis] = input;
    }
    let zFirst = null;
    if (inputs.z) {
      m.append(el("div", "row", T.gridSpacingZFirst));
      const chips = segmented(
        [[T.gridSpacingBottom, "bottom"], [T.gridSpacingTop, "top"]],
        (v) => v === zFirst,
        (v) => { zFirst = v; chips.refresh(); });
      m.append(chips);
    }
    const problem = el("div", "row warn");
    m.append(problem);
    m.append(el("div", "divider"));
    m.append(item(T.gridSpacingConfirm, null, () => {
      const spacing = {};
      for (const [axis, input] of Object.entries(inputs)) {
        const d = Number(input.value);
        if (input.value.trim() === "" || !(Number.isFinite(d) && d > 0)) {
          problem.textContent = T.gridSpacingInvalid(axis);
          return;
        }
        spacing[axis] = d;
      }
      if (inputs.z && !zFirst) {
        problem.textContent = T.gridSpacingPickZFirst;
        return;
      }
      onPick(spacing, zFirst);
    }));
    m.append(item(T.back, T.backNote, onCancel));
  },

  /**
   * Which timestep, when the file holds more than one.
   *
   * A multi-step file is not refused. It is a question with an
   * obvious answer shape — the steps are right there, and the time
   * coordinate labels them — so it is asked rather than sent back.
   */
  _panel_timestep({ timeDim, filename, group, onPick, onCancel }) {
    const m = this.menu;
    m.append(this._header(T.kicker, T.askTimestep));
    m.append(el("div", "row", T.source(filename, group)));
    m.append(el("div", "row", T.timestepCount(timeDim.size)));
    for (let i = 0; i < timeDim.size; i++) {
      m.append(item(T.timestepRow(i, timeDim.values?.[i] ?? null), null,
                    () => onPick(i)));
    }
    m.append(el("div", "divider"));
    m.append(item(T.back, T.backNote, onCancel));
  },

  /**
   * Which storage dimension is x, which is y, which is z.
   *
   * The panel that exists so that detection failing is a question rather
   * than a dead end. Three rows of three, picked in order — x, then y, then
   * z — with each pick removing that dimension from the ones still on offer,
   * so an assignment that used one dimension twice cannot be expressed.
   *
   * Sizes are shown beside the names because they are usually the tell: a
   * (512, 512, 96) field is almost never 96 wide, and the person looking at
   * this panel knows their own run.
   */
  _panel_axes({ dims, filename, reason, onPick, onCancel }) {
    const picked = {};
    const order = ["x", "y", "z"];
    // Redrawn in place after each pick rather than built once with live
    // toggles: the offer changes with every answer (a dimension already
    // spoken for stops being on offer), and rebuilding is the only way that
    // stays true without a second representation of the same state.
    const draw = () => {
      this.menu.replaceChildren();
      const mm = this.menu;
      mm.append(this._header(T.kicker, T.askAxes));
      mm.append(el("div", "row", filename));
      if (reason && !Object.keys(picked).length) {
        mm.append(el("div", "row", reason));
      }
      const next = order.find((a) => !(a in picked));
      for (const axis of order) {
        if (axis in picked) {
          const d = dims.find((q) => q.axis === picked[axis]);
          mm.append(el("div", "row", T.axisAssigned(axis, d.name, d.size)));
        }
      }
      if (next) {
        mm.append(el("div", "divider"));
        mm.append(el("h3", null, T.askAxis(next)));
        for (const d of dims) {
          if (Object.values(picked).includes(d.axis)) continue;
          mm.append(item(d.name, T.axisRow(d.name, d.size, d.axis),
                         () => { picked[next] = d.axis; draw(); }));
        }
      } else {
        mm.append(el("div", "divider"));
        mm.append(item(T.axesConfirm, null, () => onPick({ ...picked })));
      }
      mm.append(el("div", "divider"));
      if (Object.keys(picked).length) {
        mm.append(item(T.axesRestart, null, () => {
          for (const a of order) delete picked[a];
          draw();
        }));
      }
      mm.append(item(T.back, T.backNote, onCancel));
    };
    draw();
  },

  /**
   * Which variable is the liquid condensate, or the ice.
   *
   * Raised when inference did not settle it, and offering EVERY
   * three-dimensional variable in the group rather than only names the
   * condensate lists recognize. That is the point: the files this exists for
   * are the ones whose variables are called something the lists have never
   * heard of, and a chooser that could only offer recognized names had
   * nothing to say about exactly those.
   *
   * `status` is what the load already knows, composed by the caller —
   * what it inferred, and what it could not.
   */
  _panel_variable({ role, title, status, variables, filename, group,
                    offerFile, onPick, onPickFile, onCancel }) {
    const m = this.menu;
    m.append(this._header(T.kicker, title));
    m.append(el("div", "row", T.source(filename, group)));
    for (const line of status ?? []) m.append(el("div", "row", line));
    for (const v of variables) {
      m.append(item(v.name, T.variableNote(v), () => onPick(v.name)));
    }
    if (role === "ice") {
      m.append(el("div", "divider"));
      // Only offered for ice. A field with no liquid is not a field; a field
      // with no ice is most fields.
      m.append(item(T.iceNoneOption, T.iceNoneNote, () => onPick(null)));
      if (offerFile) {
        const input = el("input");
        input.type = "file";
        input.accept = ".nc,.nc4,.h5,.hdf5";
        input.style.display = "none";
        input.addEventListener("change", () => {
          if (input.files?.length) onPickFile(input.files[0]);
        });
        m.append(input);
        m.append(item(T.iceFileChoose, T.iceFileChooseNote,
                      () => input.click()));
      }
    }
    m.append(el("div", "divider"));
    m.append(item(T.back, T.backNote, onCancel));
  },

  _panel_message({ kicker, title, body, advice, actions }) {
    const m = this.menu;
    m.append(this._header(kicker, title));
    m.append(el("div", "row", body));
    if (advice) m.append(el("div", "row", advice));
    m.append(el("div", "divider"));
    for (const [label, onClick] of actions) m.append(item(label, null, onClick));
  },
};
