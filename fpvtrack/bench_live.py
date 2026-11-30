"""
How would following do live? A measurement, not part of the tool.

Live, two things differ from what `follow` does:
  - only the frames so far are known (follow looks at the whole flight before it decides);
  - a frame must not take longer to look at than the next one takes to arrive, for every pilot at once.

This follows recordings again the way it would have to be done live: frame by frame, the place
decided at once from the frames so far. With the network courses are built with, and with a much
smaller one; at ten and at five frames a second. Lap times are compared with what `follow` found.

  python -m fpvtrack.bench_live <trackdir> <workdir of a recording> [<workdir> ...]
"""

import json
import os
import sys
import time

import numpy as np

from . import video
from .describe import describe
from .follow import STEPS, likeness
from .pipeline import FPS


def live_laps(desc, ref_desc, ref_place, period, line, start, end, every):
    fps = FPS / every
    q = desc[start:end:every]
    bins = int(max(60, round(period * fps)))
    like = likeness(q, ref_desc, ref_place, bins)
    cost = -(like - like.mean(axis=1, keepdims=True)) / (like.std(axis=1, keepdims=True) + 1e-6)
    acc = cost[0].copy()
    place = np.zeros(len(q), dtype=int)
    place[0] = int(acc.argmin())
    for i in range(1, len(q)):
        best = np.full(bins, np.inf)
        for step, price in STEPS:
            best = np.minimum(best, np.roll(acc, step) + price)
        acc = best + cost[i]
        acc -= acc.min()
        # the quad does not fly backwards: of the places that fit about as well as the best, the one just ahead of where it was
        good = np.nonzero(acc <= 0.5)[0]
        ahead = (good - place[i - 1]) % bins
        place[i] = int(good[ahead.argmin()]) if ahead.min() <= 6 else int(acc.argmin())
    along = np.zeros(len(q))
    for i in range(1, len(q)):
        d = (place[i] - place[i - 1]) % bins
        along[i] = along[i - 1] + (d if d <= bins / 2 else d - bins) / bins
    along += ((place[0] + 0.5) / bins - line) % 1.0
    high = np.maximum.accumulate(along)
    t = (start + np.arange(len(q)) * every) / FPS
    passes = [float(np.interp(k, high, t)) for k in range(1, int(high[-1]) + 1)]
    return list(np.diff(passes))


def main(argv):
    trackdir, workdirs = argv[1], argv[2:]
    track = json.load(open(os.path.join(trackdir, 'track.json')))
    source = track['source']['workdir']
    own = json.load(open(os.path.join(source, 'follow.json')))
    flying = np.array([i for i, p in enumerate(own['place']) if p is not None])
    ref_place = np.array([own['place'][i] for i in flying])
    for model, width, label in (('resnet50', None, 'the network courses are built with (480 px wide)'), ('resnet18', 320, 'a small network (320 px wide)')):
        timings = []
        descs = {}
        for workdir in [source] + workdirs:
            layout = json.load(open(os.path.join(workdir, 'layout.json')))
            mask_file = os.path.join(workdir, 'mask.npy')
            layout['mask'] = np.load(mask_file) if os.path.exists(mask_file) else None
            w, h = video.small_size(layout)
            out = os.path.join(workdir, 'desc.npy' if model == 'resnet50' else f'desc_{model}_{width}.npy')
            descs[workdir] = describe(os.path.join(workdir, 'small'), video.mask_image(layout, w, h), out, model=model, width=width, timings=timings)
        print(f'\n{label}' + (f': {np.median(timings) * 1000:.0f} ms a frame on this computer (all cores, 16 frames at a time)' if timings else ''))
        ref_desc = descs[source][flying]
        for workdir in workdirs:
            follow = json.load(open(os.path.join(workdir, 'follow.json')))
            start, end = int(round(follow['takeoff'] * FPS)), int(round(follow['landed'] * FPS))
            whole = ' '.join(f"{lap['time']:.2f}" for lap in follow['laps'])
            for every in (1, 2):
                laps = live_laps(descs[workdir], ref_desc, ref_place, track['period'], track['start'], start, end, every)
                print(f"  {follow['video']}, {FPS / every:.0f} frames a second, live: {' '.join(f'{x:.2f}' for x in laps)}   (looking at the whole flight: {whole})")


if __name__ == '__main__':
    main(sys.argv)
