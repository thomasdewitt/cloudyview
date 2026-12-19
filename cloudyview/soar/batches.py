"""How much work the photon walk (lightbake.py) and the path tracer
(pathtracer.py) hand the card at once: the twin of web/soar/batches.js, whose
head says why a batch starts at few lanes and what it grows to."""

from __future__ import annotations

import math

# The lanes of the first batch.
FIRST_LANES = 4096
# The most a batch grows over the one before it.
GROWTH = 4
# The most dispatches in a batch.
DISPATCHES_MOST = 4096


class BatchSize:
    """The size of the next batch: `dispatches` of `steps` steps of `lanes`
    lanes (those of a round none of whose lanes has come to rest; the caller
    packs the others). `budget_s` is the time one should take (s),
    `lanes_most` the lanes there are buffers for, `steps_most` the steps of a
    dispatch that is not over the budget; lanes come in whole
    `workgroup`s."""

    def __init__(self, *, budget_s: float, lanes_most: int, workgroup: int,
                 steps_most: int):
        if not budget_s > 0:
            raise ValueError(f"budget_s > 0; got {budget_s}")
        if not (lanes_most >= workgroup and lanes_most % workgroup == 0):
            raise ValueError(f"lanes_most is whole workgroups of {workgroup}; "
                             f"got {lanes_most}")
        if not (steps_most >= 1 and steps_most == int(steps_most)):
            raise ValueError(f"steps_most is a whole number >= 1; got "
                             f"{steps_most}")
        self.budget_s = budget_s
        self.lanes_most = lanes_most
        self.workgroup = workgroup
        self.steps_most = int(steps_most)
        self._round = (min(FIRST_LANES, lanes_most), 1)
        self.begin_round()

    def begin_round(self):
        """A round begins, every lane flying again: at the size last found
        with all of them flying. A round's last batches have few lanes left
        and are fast; the size they lead to would be far too much for all of
        them."""
        self.lanes, self.dispatches = self._round
        self.steps = self.steps_most
        self._first = True

    def took(self, seconds: float, all_flying: bool):
        """The batch took `seconds`; `all_flying`: no lane had come to rest by
        its end. Sizes the next. Lanes are added only while all fly: one at
        rest found no ticket, and no other will."""
        more = min(self.budget_s / max(seconds, 1e-4), GROWTH)
        first, self._first = self._first, False
        each = max(math.floor(self.steps * self.dispatches * more), 1)
        share = min(each / self.steps_most, 1)     # of a full dispatch
        if (all_flying and more > 1 and self.lanes < self.lanes_most
                and self.steps == self.steps_most):
            self.lanes = self._lanes(more)
        else:
            self.steps = min(each, self.steps_most)
            self.dispatches = min(max(each // self.steps_most, 1),
                                  DISPATCHES_MOST)
        # A round of fewer photons than lanes has some at rest from the start:
        # its first batch is the nearest there is to all of them. What is over
        # the budget in full dispatches begins the next round with fewer
        # lanes.
        if all_flying or first:
            self._round = (self._lanes(share) if share < 1 else self.lanes,
                           self.dispatches)

    def _lanes(self, more: float) -> int:
        """The lanes times `more`, in whole workgroups."""
        groups = max(math.floor(self.lanes * more / self.workgroup), 1)
        return min(groups * self.workgroup, self.lanes_most)
