"""Reading a recording with ffmpeg: what it is, where the picture is in the frame, its frames."""

import json
import os
import subprocess

import numpy as np
from PIL import Image

SMALL_WIDTH = 480
SMALL_FPS = 10.0
SAMPLE_WIDTH = 320


def probe(path):
    out = subprocess.run(
        ['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries', 'stream=width,height,avg_frame_rate,r_frame_rate,codec_name,pix_fmt:format=duration,format_name', '-of', 'json', path],
        capture_output=True, text=True, check=True,
    ).stdout
    data = json.loads(out)
    stream = data['streams'][0]

    def rate(text):
        a, _, b = (text or '0/1').partition('/')
        return float(a) / float(b or 1) if float(b or 1) else 0.0

    fps = rate(stream.get('avg_frame_rate')) or rate(stream.get('r_frame_rate')) or 30.0
    # H.264 in an MP4 or MOV file is played by every browser as it is: no copy has to be made to watch it
    plays = stream.get('codec_name') == 'h264' and stream.get('pix_fmt') in ('yuv420p', 'yuvj420p') and any(k in data['format'].get('format_name', '') for k in ('mp4', 'mov'))
    return {'width': int(stream['width']), 'height': int(stream['height']), 'fps': fps, 'duration': float(data['format']['duration']), 'plays': plays}


def even(v):
    return int(v) // 2 * 2


def find_layout(path, info, report=lambda p, m: None):
    """
    Where the camera picture is inside the frame, and what in it is OSD.

    Sixty moments of the recording are looked at, two frames in a row each. Columns and rows that
    are black in all of them are bars. A pixel that does not change from one frame to the very
    next while the picture around it moves is not part of the scene: OSD text, icons, the dark
    corners of the lens.
    """
    w = SAMPLE_WIDTH
    h = even(SAMPLE_WIDTH * info['height'] / info['width'])
    pairs = []
    moments = 60
    for k in range(moments):
        t = info['duration'] * (k + 0.5) / moments
        raw = subprocess.run(
            ['ffmpeg', '-v', 'error', '-ss', f'{t:.3f}', '-i', path, '-frames:v', '2', '-vf', f'scale={w}:{h}:flags=area,format=gray', '-f', 'rawvideo', '-'],
            capture_output=True,
        ).stdout
        if len(raw) >= 2 * w * h:
            pairs.append(np.frombuffer(raw[: 2 * w * h], dtype=np.uint8).reshape(2, h, w).astype(np.int16))
        report((k + 1) / moments, 'looking where the picture is')
    if len(pairs) < 8:
        return {'crop': [0, 0, even(info['width']), even(info['height'])], 'mask': None, 'sample': [w, h]}
    frames = np.stack([p[0] for p in pairs])
    # A bar is dark most of the time over most of its length. (Not "always, everywhere": recorders
    # draw OSD into the bars, lap times down the right one for instance.)
    usual = np.median(frames, axis=0)
    cols = np.nonzero(np.median(usual, axis=0) > 16)[0]
    rows = np.nonzero(np.median(usual, axis=1) > 16)[0]
    x0, x1 = (int(cols.min()), int(cols.max()) + 1) if len(cols) else (0, w)
    y0, y1 = (int(rows.min()), int(rows.max()) + 1) if len(rows) else (0, h)
    if x0 < 0.03 * w:
        x0 = 0
    if w - x1 < 0.03 * w:
        x1 = w
    if y0 < 0.03 * h:
        y0 = 0
    if h - y1 < 0.03 * h:
        y1 = h
    # what stands still while the picture moves
    still = np.zeros((h, w), dtype=np.float32)
    moving = 0
    for a, b in pairs:
        diff = np.abs(a - b)
        if diff[y0:y1, x0:x1].mean() < 2.0:
            continue  # nothing moves here at all (the quad stands): says nothing
        moving += 1
        still += diff <= 3
    mask = None
    if moving >= 15:
        osd = (still / moving) > 0.85
        osd[:y0] = False
        osd[y1:] = False
        osd[:, :x0] = False
        osd[:, x1:] = False
        # a little wider than found: the soft edge of a glyph moves with nothing either
        grown = osd.copy()
        for dy in range(-2, 3):
            for dx in range(-2, 3):
                grown |= np.roll(np.roll(osd, dy, axis=0), dx, axis=1)
        share = grown[y0:y1, x0:x1].mean()
        if 0 < share < 0.4:
            mask = grown[y0:y1, x0:x1]
    sx = info['width'] / w
    sy = info['height'] / h
    crop = [even(x0 * sx), even(y0 * sy), even((x1 - x0) * sx), even((y1 - y0) * sy)]
    return {'crop': crop, 'mask': mask, 'sample': [w, h]}


def mask_image(layout, width, height):
    """The OSD mask at a given size: 255 where the scene is, 0 where it is not. None when there is no mask."""
    if layout['mask'] is None:
        return None
    keep = Image.fromarray(np.where(layout['mask'], 0, 255).astype(np.uint8), 'L')
    return keep.resize((width, height), Image.NEAREST)


def small_size(layout):
    _, _, cw, ch = layout['crop']
    return SMALL_WIDTH, even(SMALL_WIDTH * ch / cw)


def _run_with_progress(cmd, duration, report, message):
    process = subprocess.Popen(cmd + ['-progress', 'pipe:1', '-nostats'], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    for line in process.stdout:
        if line.startswith('out_time_us=') or line.startswith('out_time_ms='):
            try:
                report(min(1.0, int(line.split('=')[1]) / 1e6 / max(duration, 1e-3)), message)
            except ValueError:
                pass
    if process.wait() != 0:
        raise RuntimeError(f'ffmpeg failed while {message}')


def extract(path, info, layout, outdir, report=lambda p, m: None):
    """
    The recording as small frames (ten a second, the picture only), and as a video the browser
    plays: the recording itself where the browser plays it as it is, a copy made here otherwise.
    """
    frames = os.path.join(outdir, 'small')
    preview = os.path.join(outdir, 'preview.mp4')
    if os.path.isdir(frames) and os.path.exists(os.path.join(outdir, 'extracted')):
        return frames, preview
    os.makedirs(frames, exist_ok=True)
    x, y, cw, ch = layout['crop']
    sw, sh = small_size(layout)
    pw = min(960, even(info['width']))
    ph = even(pw * info['height'] / info['width'])
    small = f'crop={cw}:{ch}:{x}:{y},fps={SMALL_FPS},scale={sw}:{sh}:flags=area'
    if info.get('plays'):
        cmd = ['ffmpeg', '-v', 'error', '-y', '-i', path, '-vf', small, '-q:v', '3', os.path.join(frames, '%06d.jpg')]
        with open(os.path.join(outdir, 'direct.json'), 'w') as f:
            json.dump({'path': path}, f)
    else:
        graph = f'[0:v]split=2[a][b];[a]{small}[small];[b]scale={pw}:{ph}[view]'
        cmd = [
            'ffmpeg', '-v', 'error', '-y', '-i', path, '-filter_complex', graph,
            '-map', '[small]', '-q:v', '3', os.path.join(frames, '%06d.jpg'),
            '-map', '[view]', '-an', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '24', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', preview,
        ]
    _run_with_progress(cmd, info['duration'], report, 'reading the recording')
    open(os.path.join(outdir, 'extracted'), 'w').close()
    return frames, preview


def extract_sharp(path, layout, start, length, fps, outdir):
    """A stretch of the recording as large frames, for working out where the camera was."""
    os.makedirs(outdir, exist_ok=True)
    x, y, cw, ch = layout['crop']
    width = min(960, cw)
    height = even(width * ch / cw)
    subprocess.run(
        ['ffmpeg', '-v', 'error', '-y', '-ss', f'{start:.3f}', '-t', f'{length:.3f}', '-i', path, '-vf', f'crop={cw}:{ch}:{x}:{y},fps={fps},scale={width}:{height}:flags=area', '-q:v', '2', os.path.join(outdir, '%06d.jpg')],
        check=True,
    )
    return width, height
