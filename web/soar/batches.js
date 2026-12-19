// How much work the photon walk (lightbake.js) and the path tracer
// (pathtracer.js) hand the card at once. Each keeps up to a million lanes in
// flight, a photon or a path each, and a dispatch moves every lane some steps;
// a batch is the dispatches of one submit, waited for by itself.
// cloudyview/soar/batches.py is the Python host's twin.
//
// A driver ends a job that runs about 2 s and takes the device with it
// (benchmarking/2026-12-18-witness-perf/results.md), so a batch is sized to a
// time budget far under that, from how long the last one took. The first has
// no last one, and on a weak card a million lanes are over the limit in one
// dispatch. So it is FIRST_LANES lanes, and lanes are added while there is
// room in the budget; once all of them fly, dispatches are. A lane not yet
// dispatched is zero in its buffer, which is a lane about to take its first
// ticket, so adding one needs nothing else. A card too weak for all of them
// stays at the lanes it can carry. Where those grow dearer within a round, as
// their photons reach cloud, they take fewer steps in a dispatch: none can be
// taken away, each has a photon in flight.
//
// It is lanes and not a dispatch's steps that start small, because a lane's
// steps differ: the first only draws its photon, and in clear air the third
// costs 30 times as much (on a Radeon 610M, 2026-12-19). One step of every
// lane says nothing of the next; a dispatch's steps of a few lanes do.

"use strict";

/** The lanes of the first batch. */
export const FIRST_LANES = 4096;

/** The most a batch grows over the one before it. */
export const GROWTH = 4;

/** The most dispatches in a batch. */
export const DISPATCHES_MOST = 4096;

/**
 * The size of the next batch: `dispatches` of `steps` steps of `lanes` lanes
 * (those of a round none of whose lanes has come to rest; the caller packs the
 * others). `budgetS` — the time one should take (s); `lanesMost` — the lanes
 * there are buffers for; `workgroup` — lanes come in whole ones; `stepsMost` —
 * the steps of a dispatch that is not over the budget.
 */
export class BatchSize {
  constructor({ budgetS, lanesMost, workgroup, stepsMost }) {
    if (!(budgetS > 0)) throw new Error(`budgetS > 0; got ${budgetS}`);
    if (!(lanesMost >= workgroup && lanesMost % workgroup === 0)) {
      throw new Error(`lanesMost is whole workgroups of ${workgroup}; got ${lanesMost}`);
    }
    if (!(Number.isInteger(stepsMost) && stepsMost >= 1)) {
      throw new Error(`stepsMost is a whole number >= 1; got ${stepsMost}`);
    }
    this.budgetS = budgetS;
    this.lanesMost = lanesMost;
    this.workgroup = workgroup;
    this.stepsMost = stepsMost;
    this._round = [Math.min(FIRST_LANES, lanesMost), 1];
    this.beginRound();
  }

  /** A round begins, every lane flying again: at the size last found with all
   *  of them flying. A round's last batches have few lanes left and are fast;
   *  the size they lead to would be far too much for all of them. */
  beginRound() {
    [this.lanes, this.dispatches] = this._round;
    this.steps = this.stepsMost;
    this._first = true;
  }

  /** The batch took `seconds`; `allFlying`: no lane had come to rest by its
   *  end. Sizes the next. Lanes are added only while all fly: one at rest
   *  found no ticket, and no other will. */
  took(seconds, allFlying) {
    const more = Math.min(this.budgetS / Math.max(seconds, 1e-4), GROWTH);
    const first = this._first;
    this._first = false;
    const each = Math.max(Math.floor(this.steps * this.dispatches * more), 1);
    const share = Math.min(each / this.stepsMost, 1);    // of a full dispatch
    if (allFlying && more > 1 && this.lanes < this.lanesMost &&
        this.steps === this.stepsMost) {
      this.lanes = this._lanes(more);
    } else {
      this.steps = Math.min(each, this.stepsMost);
      this.dispatches = Math.min(Math.max(Math.floor(each / this.stepsMost), 1),
                                 DISPATCHES_MOST);
    }
    // A round of fewer photons than lanes has some at rest from the start:
    // its first batch is the nearest there is to all of them. What is over
    // the budget in full dispatches begins the next round with fewer lanes.
    if (allFlying || first) {
      this._round = [share < 1 ? this._lanes(share) : this.lanes, this.dispatches];
    }
  }

  /** The lanes times `more`, in whole workgroups. */
  _lanes(more) {
    const groups = Math.max(Math.floor(this.lanes * more / this.workgroup), 1);
    return Math.min(groups * this.workgroup, this.lanesMost);
  }
}
