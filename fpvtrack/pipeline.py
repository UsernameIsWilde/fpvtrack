"""The two jobs: build a course from a recording, and follow a recording on a course."""

import json
import os
import time

import numpy as np

from . import video
from .describe import describe
from .follow import follow, laps_from
from .laps import find_laps, flight_span
from .sfm import closed_line, from_above, places_on, reconstruct

FPS = video.SMALL_FPS
SHARP_FPS = 15.0
# Following looks at frames with a small network at a small size: a tenth of the work of the one
# courses are built with, and on real recordings the same lap times (tried at 320 and at 224
# pixels across; a frame has to be looked at in the time the next one takes to arrive).
FAST = ('resnet18', 224)
FAST_FILE = f'desc_{FAST[0]}_{FAST[1]}.npy'
REF_FILE = f'ref_{FAST[0]}_{FAST[1]}.npy'
REF_PLACES = f'ref_{FAST[0]}_{FAST[1]}_place.npy'


class Stages:
    """Progress of a job as one number: each stage has its share of the whole."""

    def __init__(self, emit, shares):
        self.emit = emit
        self.shares = shares
        self.before = 0.0
        self.share = 0.0

    def stage(self, name):
        self.before += self.share
        self.share = self.shares[name]
        return lambda p, message: self.emit(min(1.0, self.before + self.share * max(0.0, min(1.0, p))), message)


def _mask(layout):
    width, height = video.small_size(layout)
    return video.mask_image(layout, width, height)


def _load_layout(workdir):
    layout = json.load(open(os.path.join(workdir, 'layout.json')))
    mask_file = os.path.join(workdir, 'mask.npy')
    layout['mask'] = np.load(mask_file) if os.path.exists(mask_file) else None
    return layout


def _prepare(path, workdir, stages, fast=False):
    """What every job needs of a recording: its layout, its small frames, a video the browser plays, the descriptors."""
    os.makedirs(workdir, exist_ok=True)
    info = video.probe(path)
    layout_file = os.path.join(workdir, 'layout.json')
    mask_file = os.path.join(workdir, 'mask.npy')
    if os.path.exists(layout_file):
        layout = json.load(open(layout_file))
        layout['mask'] = np.load(mask_file) if os.path.exists(mask_file) else None
    else:
        layout = video.find_layout(path, info, stages.stage('layout'))
        if layout['mask'] is not None:
            np.save(mask_file, layout['mask'])
        json.dump({'crop': layout['crop'], 'sample': layout['sample']}, open(layout_file, 'w'))
    frames, _ = video.extract(path, info, layout, workdir, stages.stage('frames'))
    if fast:
        desc = describe(frames, _mask(layout), os.path.join(workdir, FAST_FILE), stages.stage('describe'), model=FAST[0], width=FAST[1])
    else:
        desc = describe(frames, _mask(layout), os.path.join(workdir, 'desc.npy'), stages.stage('describe'))
    return info, layout, desc


def _write_follow(workdir, name, info, result, track):
    """What the screen needs to show a flight on a course: where the quad is at every tenth of a second, and its laps."""
    line = track['start']
    passes, laps, progress = laps_from(result, FPS, line)
    gates = []
    for g, place in enumerate(track['gates']):
        gate_passes, _, _ = laps_from(result, FPS, place)
        gates.append({'g': g + 1, 'place': place, 'share': (place - line) % 1.0, 'passes': gate_passes})
    clean = lambda a, digits: [None if np.isnan(v) else round(float(v), digits) for v in a]
    out = {
        'video': name,
        'track': track['id'],
        # which state of the course this was worked out for: the start line and the gates can be moved afterwards
        'rev': track.get('rev', 0),
        'fps': FPS,
        'duration': info['duration'],
        'takeoff': result['start'] / FPS,
        'landed': result['end'] / FPS,
        'place': clean(result['place'], 4),
        'progress': clean(progress, 4),
        'sure': [round(float(v), 2) for v in result['sure']],
        'passes': passes,
        'laps': laps,
        'gates': gates,
    }
    json.dump(out, open(os.path.join(workdir, 'follow.json'), 'w'))
    return out


def _own_flight(workdir):
    """The frames of a followed recording in which the quad flies, and the place of each."""
    own = json.load(open(os.path.join(workdir, 'follow.json')))
    flying = np.array([i for i, place in enumerate(own['place']) if place is not None], dtype=int)
    return flying, np.array([own['place'][i] for i in flying])


def _save_reference(trackdir, workdir, report=lambda p, m: None):
    """What each place of the course looks like, for following: the frames of the flight it was built from, as the small network sees them."""
    flying, places = _own_flight(workdir)
    fast = describe(os.path.join(workdir, 'small'), _mask(_load_layout(workdir)), os.path.join(workdir, FAST_FILE), report, model=FAST[0], width=FAST[1])
    np.save(os.path.join(trackdir, REF_FILE), fast[flying].astype(np.float16))
    np.save(os.path.join(trackdir, REF_PLACES), places)


def load_track(trackdir, report=lambda p, m: None):
    track = json.load(open(os.path.join(trackdir, 'track.json')))
    if not os.path.exists(os.path.join(trackdir, REF_FILE)):
        _save_reference(trackdir, track['source']['workdir'], report)  # a course built before following used the small network
    ref_desc = np.load(os.path.join(trackdir, REF_FILE)).astype(np.float32)
    ref_place = np.load(os.path.join(trackdir, REF_PLACES))
    return track, ref_desc, ref_place


def build(path, workdir, trackdir, emit=lambda p, m: None):
    stages = Stages(emit, {'layout': 0.02, 'frames': 0.08, 'describe': 0.2, 'laps': 0.01, 'sharp': 0.03, 'sfm': 0.58, 'finish': 0.03, 'reference': 0.05})
    info, layout, desc = _prepare(path, workdir, stages)
    report = stages.stage('laps')
    report(0.0, 'looking for the laps')
    start, end = flight_span(desc, FPS)
    found = find_laps(desc, FPS, start, end)
    if found is None:
        raise RuntimeError('No laps were found in this recording: the course has to be flown at least three times in it.')

    # two laps in a row as large frames
    report = stages.stage('sharp')
    report(0.0, 'taking two laps apart')
    t0 = found['a'] / FPS
    t1 = found['c'] / FPS
    sharp = os.path.join(workdir, 'sharp')
    if not os.path.exists(os.path.join(workdir, 'sharp.json')):
        width, height = video.extract_sharp(path, layout, t0, t1 - t0, SHARP_FPS, sharp)
        json.dump({'width': width, 'height': height, 't0': t0, 't1': t1}, open(os.path.join(workdir, 'sharp.json'), 'w'))
    meta = json.load(open(os.path.join(workdir, 'sharp.json')))
    t0, width, height = meta['t0'], meta['width'], meta['height']
    names = sorted(f for f in os.listdir(sharp) if f.endswith('.jpg'))
    times = t0 + np.arange(len(names)) / SHARP_FPS
    mask_path = None
    keep = video.mask_image(layout, width, height)
    if keep is not None:
        mask_path = os.path.join(workdir, 'sharp_mask.png')
        keep.save(mask_path)
    # which frames show the same thing: neighbours in time, and the same place a lap later
    pairs = set()
    n = len(names)
    for i in range(n):
        for j in range(i + 1, min(n, i + 13)):
            pairs.add((i, j))
    seen = np.array([[a / FPS, b / FPS] for a, b, _ in found['pairs']])
    if len(seen):
        order = np.argsort(seen[:, 0])
        later = np.interp(times, seen[order, 0], seen[order, 1], left=np.nan, right=np.nan)
        for i in range(n):
            if np.isnan(later[i]):
                continue
            j = int(round((later[i] - t0) * SHARP_FPS))
            for k in range(j - 6, j + 7):
                if i < k < n:
                    pairs.add((i, k))
    placed, camera = reconstruct(sharp, mask_path, [(names[a], names[b]) for a, b in sorted(pairs)], width, height, os.path.join(workdir, 'sfm'), stages.stage('sfm'))
    report = stages.stage('finish')
    report(0.0, 'drawing the course')
    have = [i for i, name in enumerate(names) if name in placed]
    if len(have) < 0.6 * n:
        raise RuntimeError(f'The camera could be placed in only {len(have)} of {n} frames: not enough to draw the course.')
    centers = np.array([placed[names[i]][0] for i in have])
    ups = np.array([placed[names[i]][1] for i in have])
    flat, height_above = from_above(centers, ups)
    t_have = times[have]
    # the course: the first of the two laps, closed
    lap_end = found['b'] / FPS
    first = t_have < lap_end
    line = closed_line(flat[first])
    # scaled to fit a box of 100: what a metre is cannot be told from one camera
    low = line.min(axis=0)
    size = float(np.ptp(line, axis=0).max()) or 1.0
    line = (line - low) / size * 100
    flat = (flat - low) / size * 100
    places = places_on(line, flat)

    # what each place looks like: the frames of the two laps, each with its place...
    turned = np.zeros(len(places))
    for i in range(1, len(places)):
        turned[i] = turned[i - 1] + ((places[i] - places[i - 1] + 0.5) % 1.0 - 0.5)
    turned += places[0]
    index = np.arange(found['a'], min(found['c'], len(desc)))
    ref_phase = np.mod(np.interp(index / FPS, t_have, turned), 1.0)
    ref_desc = desc[index]
    # ...and then every frame of the whole flight, placed by following the flight on those two laps
    result = follow(desc, FPS, ref_desc, ref_phase, found['period'])
    flying = np.nonzero(~np.isnan(result['place']))[0]
    ref_desc = desc[flying]
    ref_phase = result['place'][flying]

    # The start line, until a gate is marked: where the quad is a second after take-off, so that a
    # flight begins its first lap as it starts. (The quad is still slow there and comes down there
    # again at the end: the first and the last lap timed at this line are rough. A gate marked with
    # G moves the line to where the race timer stands.)
    first_second = result['place'][result['start'] + int(FPS) : result['start'] + int(2 * FPS)]
    start_line = float(first_second[0]) if len(first_second) and not np.isnan(first_second[0]) else 0.0
    os.makedirs(trackdir, exist_ok=True)
    track = {
        'id': os.path.basename(os.path.normpath(trackdir)),
        'name': os.path.basename(path),
        'built': time.strftime('%Y-%m-%d %H:%M'),
        'period': found['period'],
        'line': [[round(float(x), 2), round(float(y), 2)] for x, y in line],
        'start': start_line,
        'rev': 0,
        'gates': [],
        'gate_times': [],
        'camera': camera,
        'height': float(np.ptp(height_above) / size * 100),
        'source': {'path': path, 'workdir': workdir},
    }
    np.save(os.path.join(trackdir, 'ref_desc.npy'), ref_desc.astype(np.float16))
    np.save(os.path.join(trackdir, 'ref_phase.npy'), ref_phase)
    json.dump(track, open(os.path.join(trackdir, 'track.json'), 'w'))
    out = _write_follow(workdir, os.path.basename(path), info, result, track)
    report(1.0, 'drawing the course')
    _save_reference(trackdir, workdir, stages.stage('reference'))
    emit(1.0, 'done')
    return track, out


def follow_recording(path, workdir, trackdir, emit=lambda p, m: None):
    stages = Stages(emit, {'layout': 0.05, 'frames': 0.35, 'describe': 0.5, 'follow': 0.1})
    info, _, desc = _prepare(path, workdir, stages, fast=True)
    report = stages.stage('follow')
    report(0.0, 'following the flight on the course')
    track, ref_desc, ref_phase = load_track(trackdir, report)
    result = follow(desc, FPS, ref_desc, ref_phase, track['period'])
    out = _write_follow(workdir, os.path.basename(path), info, result, track)
    report(1.0, 'done')
    return out


def recount(workdir, track):
    """The laps, gates and progress of a recording counted again from where it was found to be: after the start line or a gate was moved."""
    own = json.load(open(os.path.join(workdir, 'follow.json')))
    place = np.array([np.nan if p is None else p for p in own['place']], dtype=float)
    start, end = int(round(own['takeoff'] * FPS)), int(round(own['landed'] * FPS))
    turned = np.full(len(place), np.nan)
    total = 0.0
    for i in range(start, min(end, len(place))):
        if i > start and not np.isnan(place[i]) and not np.isnan(place[i - 1]):
            total += (place[i] - place[i - 1]) % 1.0
        turned[i] = total
    result = {'start': start, 'end': end, 'place': place, 'turned': turned, 'sure': np.array(own['sure'])}
    return _write_follow(workdir, own['video'], {'duration': own['duration']}, result, track)


def set_gates(trackdir, times):
    """Gates marked on the recording the course was built from: each is where the quad was at that moment. The first one is the start line."""
    track = json.load(open(os.path.join(trackdir, 'track.json')))
    workdir = track['source']['workdir']
    own = json.load(open(os.path.join(workdir, 'follow.json')))
    places = []
    kept = []
    for t in sorted(times):
        i = int(round(t * FPS))
        if 0 <= i < len(own['place']) and own['place'][i] is not None:
            places.append(float(own['place'][i]))
            kept.append(float(t))
    if places:
        track['start'] = places[0]
        # in the order flown from the start line
        order = np.argsort([(p - places[0]) % 1.0 for p in places])
        track['gates'] = [places[i] for i in order]
        track['gate_times'] = [kept[i] for i in order]
    else:
        track['gates'] = []
        track['gate_times'] = []
        # no gate: the start line is where the quad is a second after take-off
        after = [p for p in own['place'][int(round(own['takeoff'] * FPS)) + int(FPS) :] if p is not None]
        if after:
            track['start'] = float(after[0])
    track['rev'] = int(track.get('rev', 0)) + 1
    json.dump(track, open(os.path.join(trackdir, 'track.json'), 'w'))
    # the recording the course was built from: its laps are counted from the new start line
    recount(workdir, track)
    return track


def live_setup(trackdir):
    """
    What following live needs of a course: what each of its places looks like, and where the camera
    picture is in the frame and what in it is OSD. The last two are taken from the recording the
    course was built from: a feed of the same race comes from the same kind of recorder, and a feed
    that is live cannot be looked through beforehand.
    """
    track, ref_desc, ref_place = load_track(trackdir)
    workdir = track['source']['workdir']
    crop = [0.0, 0.0, 1.0, 1.0]
    keep = None
    try:
        layout = _load_layout(workdir)
        x, y, w, h = layout['crop']
        if layout['mask'] is not None:
            sample_w, sample_h = layout['sample']
            rows, cols = layout['mask'].shape
            full_w = w * sample_w / cols
            full_h = h * sample_h / rows
        else:
            info = video.probe(track['source']['path'])
            full_w, full_h = info['width'], info['height']
        crop = [x / full_w, y / full_h, w / full_w, h / full_h]
        keep = _mask(layout)
    except (OSError, ValueError, KeyError):
        pass  # the recording's folder is gone: the whole frame is taken as the picture
    return track, ref_desc, ref_place, crop, keep


def make_preview(path, workdir, emit=lambda p, m: None):
    """A copy of a recording that the browser plays, for a recording it cannot play as it is."""
    os.makedirs(workdir, exist_ok=True)
    out = os.path.join(workdir, 'preview.mp4')
    if os.path.exists(out):
        return out
    info = video.probe(path)
    width = min(960, video.even(info['width']))
    height = video.even(width * info['height'] / info['width'])
    part = out + '.part.mp4'
    video._run_with_progress(
        ['ffmpeg', '-v', 'error', '-y', '-i', path, '-vf', f'scale={width}:{height}', '-an', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '24', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', part],
        info['duration'], emit, 'making a copy the browser can play',
    )
    os.replace(part, out)
    return out
