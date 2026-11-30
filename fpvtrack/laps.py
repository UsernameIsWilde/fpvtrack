"""Where the quad flies and where its laps are, from what the frames look like."""

import numpy as np


def flight_span(desc, fps):
    """
    First and last frame of the flight. While the quad stands, one frame looks like the next; in
    the air it does not (with the network courses are built with, descriptors of two frames in a
    row differ by about 0.02 standing and 0.1 flying; with the small one by 0.001 and 0.04). So
    the flight is where frames change at least nearly half as much as they do when they change
    most. A recording in which they never stand still is all flight.
    """
    n = len(desc)
    if n < 3:
        return 0, n
    change = np.concatenate([[0.0], 1 - np.sum(desc[1:] * desc[:-1], axis=1)])
    window = max(1, int(round(fps)))
    smooth = np.convolve(change, np.ones(window) / window, mode='same')
    most = np.percentile(smooth, 90)
    if most < 3 * smooth[window:-window].min() if n > 3 * window else True:
        return 0, n
    flying = np.nonzero(smooth > 0.45 * most)[0]
    if len(flying) == 0:
        return 0, n
    return int(flying[0]), int(flying[-1]) + 1


def along_time(sim, reach=5):
    """Likeness of two moments judged on the frames around them too: sim[i, j] averaged along i+k, j+k."""
    n, m = sim.shape
    out = np.zeros_like(sim)
    count = np.zeros_like(sim)
    for k in range(-reach, reach + 1):
        a0, a1 = max(0, -k), n - max(0, k)
        b0, b1 = max(0, -k), m - max(0, k)
        rows = min(a1 - a0, b1 - b0)
        if rows <= 0:
            continue
        out[a0 : a0 + rows, b0 : b0 + rows] += sim[a0 + k : a0 + k + rows, b0 + k : b0 + k + rows]
        count[a0 : a0 + rows, b0 : b0 + rows] += 1
    return out / np.maximum(count, 1)


def find_laps(desc, fps, start, end):
    """
    The lap time and two laps in a row to build the course from.

    Every moment of the flight is looked for earlier in the flight: the nearest time the same
    place was seen is one lap ago. Returns None when the flight does not come back to where it was
    (fewer than about two laps, or no laps at all).
    """
    d = desc[start:end]
    n = len(d)
    least = int(round(5 * fps))  # no lap is shorter than this
    if n < 3 * least:
        return None
    sim = along_time(d @ d.T)
    lags = []
    for i in range(least + 1, n):
        row = sim[i, : i - least]
        top = row.max()
        if top < 0.8:
            continue
        near = np.nonzero(row >= 0.97 * top)[0]
        lags.append(i - int(near.max()))
    if len(lags) < 3 * fps:
        return None
    lags = np.array(lags)
    # the lap time most moments agree on (not a clamp at the shortest lap, not two laps)
    real = lags[lags > least + fps]
    if len(real) < 3 * fps:
        return None
    hist = np.bincount(np.round(real / fps).astype(int))
    mode = int(hist.argmax())
    agree = real[np.abs(real / fps - mode) <= 0.25 * mode]
    if len(agree) < 0.3 * len(real):
        return None
    period = float(np.median(agree))

    def next_visit(i):
        lo = int(i + 0.72 * period)
        hi = int(min(n, i + 1.4 * period))
        if hi - lo < 3:
            return None, 0.0
        j = lo + int(sim[i, lo:hi].argmax())
        return j, float(sim[i, j])

    # two laps in a row, each moment of the first seen again in the second: the pair that fits best,
    # not the lap from the start block if another one is there
    best = None
    for a in range(0, n, max(1, int(fps))):
        b, _ = next_visit(a)
        if b is None:
            continue
        c, _ = next_visit(b)
        if c is None:
            continue
        scores = [next_visit(i)[1] for i in range(a, b, max(1, int(fps / 2)))]
        if len(scores) < 4:
            continue
        score = float(np.mean(scores)) - (0.02 if a < 0.5 * period else 0.0)
        if best is None or score > best[0]:
            best = (score, a, b, c)
    if best is None:
        return None
    _, a, b, c = best
    # the same moment a lap later, for every moment of the first lap
    pairs = []
    for i in range(a, b):
        j, s = next_visit(i)
        if j is not None:
            pairs.append((start + i, start + j, s))
    return {'period': period / fps, 'a': start + a, 'b': start + b, 'c': start + c, 'pairs': pairs, 'score': best[0]}
