"""Where on the course the quad is, from what its camera sees."""

import numpy as np

from .laps import flight_span

STEPS = [(0, 0.6), (1, 0.0), (2, 0.1), (3, 0.5), (4, 1.0)]


def likeness(desc, ref_desc, ref_phase, bins):
    """How like each place of the lap every frame is: the best reference frame at that place."""
    sim = desc @ ref_desc.T
    bin_of = np.minimum(bins - 1, (np.mod(ref_phase, 1.0) * bins).astype(int))
    like = np.full((len(desc), bins), np.nan, dtype=np.float32)
    for b in range(bins):
        cols = np.nonzero(bin_of == b)[0]
        if len(cols):
            like[:, b] = sim[:, cols].max(axis=1)
    # places no reference frame fell into take what their neighbours say
    empty = np.nonzero(np.isnan(like[0]))[0] if len(like) else []
    for b in empty:
        for step in range(1, bins):
            left, right = (b - step) % bins, (b + step) % bins
            if not np.isnan(like[0, left]):
                like[:, b] = like[:, left]
                break
            if not np.isnan(like[0, right]):
                like[:, b] = like[:, right]
                break
    return like


def walk(like):
    """
    The way round the lap that fits all frames best (Viterbi): from one frame to the next the quad
    stays where it is or moves on by up to four places; it never goes back.
    Returns the place at every frame (a whole number of bins).
    """
    n, bins = like.shape
    cost = -(like - like.mean(axis=1, keepdims=True)) / (like.std(axis=1, keepdims=True) + 1e-6)
    acc = cost[0].copy()
    back = np.zeros((n, bins), dtype=np.int8)
    for i in range(1, n):
        best = np.full(bins, np.inf)
        arg = np.zeros(bins, dtype=np.int8)
        for step, price in STEPS:
            cand = np.roll(acc, step) + price
            better = cand < best
            best[better] = cand[better]
            arg[better] = step
        back[i] = arg
        acc = best + cost[i]
    path = np.zeros(n, dtype=int)
    path[-1] = int(acc.argmin())
    for i in range(n - 1, 0, -1):
        path[i - 1] = (path[i] - back[i][path[i]]) % bins
    sure = -cost[np.arange(n), path]  # how clearly the place stands out in each frame (in standard deviations)
    return path, sure


def follow(desc, fps, ref_desc, ref_phase, period):
    """
    The flight on the course. Returns, for every frame of the recording, the place on the lap
    (0..1, NaN where the quad does not fly) and the laps flown so far counted on from the first
    frame of the flight (a number that only grows).
    """
    n = len(desc)
    start, end = flight_span(desc, fps)
    place = np.full(n, np.nan)
    turned = np.full(n, np.nan)
    sure = np.zeros(n)
    if end - start < 3 * fps:
        return {'start': start, 'end': end, 'place': place, 'turned': turned, 'sure': sure}
    # a place is as far as the quad flies between two frames on average: the walk then moves on by about one a frame
    bins = int(max(60, round(period * fps)))
    like = likeness(desc[start:end], ref_desc, ref_phase, bins)
    path, clear = walk(like)
    total = 0.0
    for i in range(len(path)):
        if i:
            total += ((path[i] - path[i - 1]) % bins) / bins
        place[start + i] = (path[i] + 0.5) / bins
        turned[start + i] = total
    sure[start:end] = clear
    return {'start': start, 'end': end, 'place': place, 'turned': turned, 'sure': sure}


def laps_from(result, fps, line):
    """
    Passes of the start line (a place 0..1) with their times, and the laps between them.
    Also the progress at every frame: laps since the first pass of the line plus the share of the
    lap behind the quad (negative before the first pass: the way to the line).
    """
    place, turned = result['place'], result['turned']
    n = len(place)
    progress = np.full(n, np.nan)
    start, end = result['start'], result['end']
    if end <= start:
        return [], [], progress
    # distance round the lap since the line was (or would have been) passed, counted on
    offset = (place[start] - line) % 1.0
    along = turned[start:end] + offset  # whole numbers are passes of the line
    progress[start:end] = along - 1.0   # lap 1 begins at the first pass
    times = np.arange(start, end) / fps
    passes = []
    k = 1
    while k <= along[-1]:
        i = int(np.searchsorted(along, k))
        if i <= 0 or i >= len(along):
            break
        a0, a1 = along[i - 1], along[i]
        t = times[i - 1] + (k - a0) / max(1e-9, a1 - a0) * (times[i] - times[i - 1])
        passes.append(float(t))
        k += 1
    laps = [{'n': i + 1, 'start': passes[i], 'end': passes[i + 1], 'time': passes[i + 1] - passes[i]} for i in range(len(passes) - 1)]
    return passes, laps, progress
