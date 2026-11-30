"""
Following a flight as it happens: frame by frame, the place decided at once.

This is what a race needs: a frame comes in from a pilot's camera (or from a recording that is
being played), and where the quad is on the course is known a moment later, from that frame and
the ones before it. Nothing of the flight is known ahead.

  - The frame is described (the small network), and compared with what every place of the course
    looks like.
  - A walk round the lap is kept that fits all frames so far (the same walk `follow` makes over a
    whole recording, carried on by one step per frame): from one frame to the next the quad stays
    or moves on, by about as far as the time between the two frames lets it; it never goes back.
  - While one frame looks like the next the quad stands, and the walk waits.
"""

import io

import numpy as np
from PIL import Image

from .describe import MEAN, PAINT, STD, _load_model

# One place of the course is what the quad flies in this many seconds on average.
PLACE_SECONDS = 0.1
# The best place has to stand out from every other place by this much, for this many frames, to be believed.
CLEAR = 1.5
CLEAR_FRAMES = 4


def step_prices(expected, reach):
    """
    What it costs the walk to move on by 0, 1, 2, ... places when `expected` places is what the
    time since the last frame makes likely: nothing for the expected step, little for going up to
    twice as far (the quad is faster than average there), more for standing or leaping.
    """
    prices = []
    for step in range(reach + 1):
        if step <= expected:
            prices.append(0.6 * (expected - step) / max(expected, 1e-6))
        else:
            over = (step - expected) / max(expected, 1.0)
            prices.append(0.1 * over if over <= 1 else 0.1 + 0.45 * (over - 1))
    return prices


class LiveFollower:
    """The place of one quad on a course, kept up to date frame by frame."""

    def __init__(self, ref_desc, ref_place, period, line, gates=()):
        self.bins = int(max(60, round(period / PLACE_SECONDS)))
        self.ref = ref_desc
        self.bin_of = np.minimum(self.bins - 1, (np.mod(ref_place, 1.0) * self.bins).astype(int))
        self.filled = np.array([np.any(self.bin_of == b) for b in range(self.bins)])
        self.line = float(line) % 1.0
        self.gates = [float(g) % 1.0 for g in gates]
        # how much one frame differs from the one a tenth of a second before it while the quad flies
        change = 1 - np.sum(ref_desc[1:] * ref_desc[:-1], axis=1)
        self.flying_change = float(np.median(change)) if len(change) else 0.03
        self.reset()

    def reset(self):
        """Another flight, or the same recording from another moment: nothing so far counts."""
        self.acc = None
        self.place = None       # in bins
        self.along = 0.0        # laps flown since the start line would have been passed
        self.high = 0.0
        self.last_t = None
        self.last_desc = None
        self.still_for = 0.0
        self.standing = True
        self.clear_run = 0
        self.tracking = False
        self.passes = []
        self.margin = 0.0
        self.took_off = None
        self.period = self.bins * PLACE_SECONDS

    def _like(self, desc):
        sim = self.ref @ desc
        like = np.full(self.bins, -1.0, dtype=np.float32)
        np.maximum.at(like, self.bin_of, sim)
        if not self.filled.all():  # places no frame of the course fell into take what their neighbours say
            idx = np.nonzero(self.filled)[0]
            for b in np.nonzero(~self.filled)[0]:
                like[b] = like[idx[np.argmin(np.minimum((idx - b) % self.bins, (b - idx) % self.bins))]]
        return like

    def push(self, desc, t):
        """One frame: its descriptor and its time in seconds. Returns what is known now (see `state`)."""
        if self.last_t is not None and (t < self.last_t - 0.05 or t - self.last_t > 3.0):
            self.reset()  # the recording was moved to another moment, or the picture was gone for long
        dt = 0.1 if self.last_t is None else max(1e-3, t - self.last_t)
        # standing: this frame looks like the one before it (judged for a tenth of a second)
        if self.last_desc is not None:
            # (frames closer together than a tenth of a second differ less; frames further apart do not differ more in proportion)
            change = (1 - float(self.last_desc @ desc)) * max(1.0, PLACE_SECONDS / dt)
            if change < 0.3 * self.flying_change:
                self.still_for += dt
            else:
                self.still_for = 0.0
                if self.standing:
                    self.took_off = t
                self.standing = False
        self.last_desc = desc
        previous_t = self.last_t
        self.last_t = t
        if self.still_for >= 1.0:
            if not self.standing:
                self.standing = True
                self.acc = None        # where it takes off again is not known
                self.tracking = False
                self.clear_run = 0
            return self.state()
        if self.standing:
            return self.state()

        like = self._like(desc)
        cost = -(like - like.mean()) / (like.std() + 1e-6)
        if self.acc is None:
            self.acc = cost.copy()
            self.place = int(self.acc.argmin())
            self.along = ((self.place + 0.5) / self.bins - self.line) % 1.0
            self.high = self.along
        else:
            expected = dt / PLACE_SECONDS
            prices = step_prices(expected, int(np.ceil(4 * max(expected, 1.0))))
            best = np.full(self.bins, np.inf)
            for step, price in enumerate(prices):
                best = np.minimum(best, np.roll(self.acc, step) + price)
            self.acc = best + cost
            self.acc -= self.acc.min()
            # the quad does not fly backwards: of the places that fit about as well as the best, the one just ahead of where it was
            good = np.nonzero(self.acc <= 0.5)[0]
            ahead = (good - self.place) % self.bins
            reach = int(np.ceil(6 * max(expected, 1.0)))
            carried_on = ahead.min() <= reach
            new = int(good[ahead.argmin()]) if carried_on else int(self.acc.argmin())
            if not carried_on and not self.tracking:
                # found elsewhere before the place was believed: what was counted so far was on a wrong way
                self.place = new
                self.along = ((new + 0.5) / self.bins - self.line) % 1.0
                self.high = self.along
                self.passes = []
            moved = (new - self.place) % self.bins
            if moved > self.bins / 2:
                moved -= self.bins
            before = self.high
            self.place = new
            self.along += moved / self.bins
            if self.along > self.high:
                self.high = self.along
                if previous_t is not None:
                    for k in range(int(np.floor(before)) + 1, int(np.floor(self.high)) + 1):
                        share = (k - before) / max(1e-9, self.high - before)
                        self.passes.append(previous_t + share * (t - previous_t))
        # how clearly the place stands out from places elsewhere on the course
        d = np.abs(np.arange(self.bins) - self.place)
        elsewhere = self.acc[np.minimum(d, self.bins - d) > 0.06 * self.bins]
        self.margin = float(elsewhere.min() - self.acc[self.place]) if len(elsewhere) else 0.0
        if self.margin >= CLEAR:
            self.clear_run += 1
            if self.clear_run >= CLEAR_FRAMES and not self.tracking:
                # the line passed on the way here, a moment before the place was believed, counts
                self.tracking = True
                # A start line right after the start block is passed before anything is known. A
                # quad that took off a moment ago and is found a little way past the line has passed
                # it: its first lap began then (when, is reckoned from how far past the line it is).
                share = ((self.place + 0.5) / self.bins - self.line) % 1.0
                if not self.passes and self.took_off is not None and t - self.took_off < 0.5 * self.period and share < 0.5:
                    self.passes = [max(self.took_off, t - share * self.period)]
        elif not self.tracking:
            self.clear_run = 0
        return self.state()

    def state(self):
        if self.standing or self.acc is None:
            return {'status': 'standing' if self.standing else 'searching', 'place': None, 'progress': None, 'lap': 0, 'passes': list(self.passes), 'laps': self._laps(), 'sure': 0.0}
        place = (self.place + 0.5) / self.bins
        if not self.tracking:
            return {'status': 'searching', 'place': None, 'progress': None, 'lap': 0, 'passes': list(self.passes), 'laps': self._laps(), 'sure': round(self.margin, 2)}
        # laps since the first pass of the line that was seen, plus the share of the lap flown; negative on the way to it
        progress = (len(self.passes) - 1) + ((place - self.line) % 1.0) if self.passes else ((place - self.line) % 1.0) - 1.0
        return {'status': 'tracking', 'place': round(place, 4), 'progress': round(progress, 4), 'lap': len(self.passes), 'passes': list(self.passes), 'laps': self._laps(), 'sure': round(self.margin, 2)}

    def _laps(self):
        return [{'n': i + 1, 'start': self.passes[i], 'end': self.passes[i + 1], 'time': self.passes[i + 1] - self.passes[i]} for i in range(len(self.passes) - 1)]


class FrameDescriber:
    """Turns a picture as it arrives (JPEG bytes, the camera picture only) into its descriptor."""

    def __init__(self, model, width, keep_mask=None):
        self.model = model
        self.width = width
        self.keep_mask = keep_mask  # an image: 0 where the picture shows OSD
        self._paint = {}

    def describe(self, jpeg):
        torch, body, top = _load_model(self.model)
        image = Image.open(io.BytesIO(jpeg)).convert('RGB')
        height = int(round(image.height * self.width / image.width))
        if image.width != self.width:
            image = image.resize((self.width, height), Image.BILINEAR)
        a = np.asarray(image, dtype=np.uint8).copy()
        if self.keep_mask is not None:
            key = a.shape[:2]
            if key not in self._paint:
                self._paint[key] = np.asarray(self.keep_mask.resize((a.shape[1], a.shape[0]), Image.NEAREST)) == 0
            a[self._paint[key]] = PAINT
        x = torch.from_numpy(((a.astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1))[None]
        with torch.no_grad():
            f3 = body(x)
            f4 = top(f3)
            pooled = lambda v: v.clamp(min=1e-6).pow(3.0).mean(dim=(2, 3)).pow(1 / 3.0)
            both = torch.cat([torch.nn.functional.normalize(pooled(f3), dim=1), torch.nn.functional.normalize(pooled(f4), dim=1)], dim=1)
            return torch.nn.functional.normalize(both, dim=1).numpy()[0]
