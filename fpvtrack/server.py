"""
The local server of FPV Track: serves the one page, runs the jobs, hands out their results.

  python -m fpvtrack.server [--port 3100] [--open]

Everything stays on this computer. The server listens on 127.0.0.1 only and answers only its own
page: a recording is read where it is on disk (the page picks it through `browse`), and what is
worked out from it is kept in ~/.cache/fpv-track (or FPV_TRACK_DIR), so a recording is worked
through once.
"""

import argparse
import hashlib
import json
import math
import os
import re
import secrets
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.parse
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(ROOT)
DATA = os.environ.get('FPV_TRACK_DIR') or os.path.join(os.path.expanduser('~'), '.cache', 'fpv-track')
VIDEOS = os.path.join(DATA, 'videos')
TRACKS = os.path.join(DATA, 'tracks')
STATE = os.path.join(DATA, 'state.json')
VIDEO = re.compile(r'\.(mp4|m4v|mov|mkv|avi|webm|ts|m2ts|mts|flv|wmv|mpg|mpeg|3gp)$', re.I)
SAFE = re.compile(r'^[A-Za-z0-9_-]{1,64}$')
# What this server can do, as a number the page checks: a page that is newer than the server that
# hands it out (the server was left running while the files changed) says so instead of failing.
API = 3
LOCAL = {'localhost', '127.0.0.1', '[::1]'}

jobs = {}
children = set()
lock = threading.Lock()
# Following live: one session a feed. The network is loaded once and used by one frame at a time.
sessions = {}
courses = {}
model_lock = threading.Lock()
# Every frame is looked at on one and the same thread. (The server answers each request on a
# thread of its own, and the network, called from a new thread every time, sets up its helpers
# anew every time: 300 ms a frame instead of 40.)
looker = ThreadPoolExecutor(max_workers=1, thread_name_prefix='looker')


def course_for_live(track_id):
    """What following live needs of a course, loaded once and kept (and loaded again when its start line or gates were moved)."""
    from . import pipeline

    trackdir = os.path.join(TRACKS, track_id)
    rev = (read_json(os.path.join(trackdir, 'track.json')) or {}).get('rev', 0)
    kept = courses.get(track_id)
    if kept is None or kept['rev'] != rev:
        track, ref_desc, ref_place, crop, keep = pipeline.live_setup(trackdir)
        kept = {'rev': rev, 'track': track, 'ref_desc': ref_desc, 'ref_place': ref_place, 'crop': crop, 'keep': keep}
        courses[track_id] = kept
    return kept


def warm_up():
    """Loads the network before the first frame asks for it (it takes a few seconds)."""
    try:
        current = state().get('current')
        if current and os.path.exists(os.path.join(TRACKS, current, 'track.json')):
            from . import pipeline
            from .describe import _load_model

            with model_lock:
                looker.submit(_load_model, pipeline.FAST[0]).result()
                course_for_live(current)
    except Exception as error:  # the first frame will say what is wrong
        print(f'[fpv-track] the network could not be loaded ahead of time: {error}', flush=True)


def read_json(path, default=None):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def state():
    return read_json(STATE, None) or {'current': None, 'lastDir': None}


def save_state(**changes):
    with lock:
        now = state()
        now.update(changes)
        with open(STATE, 'w') as f:
            json.dump(now, f)


def key_of(path):
    """The folder a recording's results are kept in: named by where the file is, how large and how old."""
    st = os.stat(path)
    stamp = int(math.floor(st.st_mtime_ns / 1e6 + 0.5))
    return hashlib.sha1(f'{path}|{st.st_size}|{stamp}'.encode()).hexdigest()[:16]


def track_summary(track_id, with_line=True):
    track = read_json(os.path.join(TRACKS, track_id, 'track.json'))
    if not track:
        return None
    out = {
        'id': track_id,
        'name': track.get('name'),
        'built': track.get('built'),
        'period': track.get('period'),
        'start': track.get('start'),
        'gates': track.get('gates', []),
        'gateTimes': track.get('gate_times', []),
        'camera': track.get('camera'),
        'sourcePath': (track.get('source') or {}).get('path'),
    }
    if with_line:
        out['line'] = track.get('line')
    return out


def running():
    return next((job for job in jobs.values() if job['state'] == 'running'), None)


def run(job, args, on_done=None):
    """Runs one job of the track builder in a process of its own and follows what it reports."""
    jobs[job['id']] = job

    def work():
        try:
            child = subprocess.Popen([sys.executable, '-m', 'fpvtrack.cli'] + args, cwd=PROJECT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        except OSError as error:
            job['state'] = 'error'
            job['error'] = f'The track builder could not be started ({error}).'
            return
        children.add(child)
        last_error = ['']

        def errors():
            for line in child.stderr:
                line = line.strip()
                # the libraries log their progress here; the last line that is not such a log is kept in case the job dies
                if line and not re.match(r'^[IWE]\d{8} ', line):
                    last_error[0] = line[:400]

        threading.Thread(target=errors, daemon=True).start()
        for line in child.stdout:
            line = line.strip()
            if not line.startswith('{'):
                continue
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if isinstance(event.get('progress'), (int, float)):
                job['progress'] = event['progress']
            if isinstance(event.get('message'), str):
                job['message'] = event['message']
            if isinstance(event.get('error'), str):
                job['error'] = event['error']
        code = child.wait()
        children.discard(child)
        if code == 0 and not job['error']:
            job['state'] = 'done'
            job['progress'] = 1
            if on_done:
                on_done()
        else:
            job['state'] = 'error'
            job['error'] = job['error'] or last_error[0] or f'The track builder stopped (exit code {code}).'
        print(f"[fpv-track] {job['kind']} {job['name']}: {job['state']}" + (f" ({job['error']})" if job['error'] else '') + f" after {round(time.time() - job['started'])} s", flush=True)

    threading.Thread(target=work, daemon=True).start()


def new_job(kind, name, video_key=None, track_id=None, message='starting'):
    return {'id': secrets.token_hex(6), 'kind': kind, 'state': 'running', 'progress': 0, 'message': message, 'error': None, 'videoKey': video_key, 'trackId': track_id, 'name': name, 'started': time.time()}


class Handler(BaseHTTPRequestHandler):
    server_version = 'fpv-track'
    protocol_version = 'HTTP/1.1'

    def log_message(self, *args):  # quiet: one line a job is enough
        pass

    def handle(self):
        try:
            super().handle()
        except (ConnectionResetError, BrokenPipeError):
            pass  # the browser dropped the connection (it does when it seeks in a video): nothing is wrong

    # --- answers ---------------------------------------------------------------
    def send_json(self, data, status=200):
        body = json.dumps(data).encode()
        self.send_response(status)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(body)

    def fail(self, status, message, **more):
        self.send_json({'error': message, **more}, status)

    def send_file(self, path, content_type):
        """A file, in parts when the browser asks for parts (it does for video: that is how it seeks)."""
        size = os.path.getsize(path)
        start, end = 0, size - 1
        wanted = re.match(r'bytes=(\d*)-(\d*)$', self.headers.get('Range', '').strip())
        partial = False
        if wanted and (wanted.group(1) or wanted.group(2)):
            if wanted.group(1):
                start = int(wanted.group(1))
                if wanted.group(2):
                    end = min(size - 1, int(wanted.group(2)))
            else:
                start = max(0, size - int(wanted.group(2)))
            if start > end or start >= size:
                self.send_response(416)
                self.send_header('Content-Range', f'bytes */{size}')
                self.send_header('Content-Length', '0')
                self.end_headers()
                return
            partial = True
        self.send_response(206 if partial else 200)
        self.send_header('Content-Type', content_type)
        self.send_header('Accept-Ranges', 'bytes')
        self.send_header('Content-Length', str(end - start + 1))
        if partial:
            self.send_header('Content-Range', f'bytes {start}-{end}/{size}')
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        try:
            with open(path, 'rb') as f:
                f.seek(start)
                left = end - start + 1
                while left > 0:
                    chunk = f.read(min(256 * 1024, left))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    left -= len(chunk)
        except (BrokenPipeError, ConnectionResetError):
            pass  # the browser has what it wanted

    # --- who may ask -----------------------------------------------------------
    def allowed(self):
        """Only this computer's own page: no other site, and no page that merely points a name at 127.0.0.1."""
        host = self.headers.get('Host', '').lower()
        name = host.rsplit(':', 1)[0] if not host.endswith(']') else host
        if name not in LOCAL:
            self.fail(403, 'This server only answers on localhost.')
            return False
        origin = self.headers.get('Origin')
        if origin and origin != 'null':
            if urllib.parse.urlsplit(origin).netloc.lower() != host:
                self.fail(403, 'Cross-origin requests are not accepted.')
                return False
        elif origin == 'null' and self.command != 'GET':
            self.fail(403, 'Cross-origin requests are not accepted.')
            return False
        site = self.headers.get('Sec-Fetch-Site')
        if site and site not in ('same-origin', 'none'):
            self.fail(403, 'Cross-origin requests are not accepted.')
            return False
        return True

    def raw_body(self, limit=4 * 1024 * 1024):
        length = int(self.headers.get('Content-Length') or 0)
        return self.rfile.read(length) if 0 < length <= limit else b''

    def body(self):
        try:
            length = int(self.headers.get('Content-Length') or 0)
            return json.loads(self.rfile.read(min(length, 256 * 1024)) or b'{}') if length else {}
        except ValueError:
            return {}

    # --- routes ----------------------------------------------------------------
    def do_GET(self):
        if not self.allowed():
            return
        url = urllib.parse.urlsplit(self.path)
        path = url.path
        query = urllib.parse.parse_qs(url.query)
        if path in ('/', '/index.html'):
            return self.send_file(os.path.join(ROOT, 'web', 'index.html'), 'text/html; charset=utf-8')
        if path == '/favicon.ico':
            self.send_response(204)
            self.send_header('Content-Length', '0')
            self.end_headers()
            return
        if path == '/api/track/state':
            current = state().get('current')
            tracks = [t for t in (track_summary(i, with_line=False) for i in sorted(os.listdir(TRACKS))) if t]
            busy = running()
            return self.send_json({'api': API, 'current': current if current and os.path.exists(os.path.join(TRACKS, current, 'track.json')) else None, 'tracks': tracks, 'job': busy['id'] if busy else None, 'lastDir': state().get('lastDir')})
        match = re.match(r'^/api/track/track/([^/]+)$', path)
        if match:
            track = track_summary(match.group(1)) if SAFE.match(match.group(1)) else None
            return self.send_json(track) if track else self.fail(404, 'No such course.')
        if path == '/api/track/browse':
            return self.browse((query.get('dir') or [''])[0])
        match = re.match(r'^/api/track/job/([^/]+)$', path)
        if match:
            job = jobs.get(match.group(1))
            return self.send_json({**job, 'seconds': round(time.time() - job['started'])}) if job else self.fail(404, 'No such job.')
        match = re.match(r'^/api/track/video/([^/]+)/(follow|preview\.mp4)$', path)
        if match and SAFE.match(match.group(1)):
            workdir = os.path.join(VIDEOS, match.group(1))
            if match.group(2) == 'follow':
                data = read_json(os.path.join(workdir, 'follow.json'))
                return self.send_json(data) if data else self.fail(404, 'This recording has not been followed yet.')
            preview = os.path.join(workdir, 'preview.mp4')
            if os.path.exists(preview):
                return self.send_file(preview, 'video/mp4')
            # a recording the browser plays as it is has no copy: the file itself is played
            direct = (read_json(os.path.join(workdir, 'direct.json')) or {}).get('path')
            if direct and os.path.isfile(direct) and VIDEO.search(direct):
                return self.send_file(direct, 'video/mp4')
            return self.fail(404, 'No such video.')
        match = re.match(r'^/api/track/live/([^/]+)/video$', path)
        if match:
            session = sessions.get(match.group(1))
            if not session or not os.path.isfile(session['video']):
                return self.fail(404, 'No such feed.')
            return self.send_file(session['video'], 'video/mp4')
        self.fail(404, 'Not found.')

    def browse(self, wanted):
        home = os.path.expanduser('~')
        folder = os.path.abspath(wanted or state().get('lastDir') or home)
        if not os.path.isdir(folder):
            folder = home
        dirs, files = [], []
        try:
            for name in os.listdir(folder):
                if name.startswith('.'):
                    continue
                full = os.path.join(folder, name)
                try:
                    if os.path.isdir(full):
                        dirs.append({'name': name, 'path': full})
                    elif os.path.isfile(full) and VIDEO.search(name):
                        files.append({'name': name, 'path': full, 'size': os.path.getsize(full)})
                except OSError:
                    pass  # a broken link, a folder that may not be read: left out
        except OSError:
            return self.fail(403, 'This folder cannot be read.')
        natural = lambda entry: [int(part) if part.isdigit() else part.lower() for part in re.split(r'(\d+)', entry['name'])]
        parent = os.path.dirname(folder)
        places = []
        for place in (home, f'/media/{os.path.basename(home)}', '/media', '/mnt', '/run/media'):
            if os.path.isdir(place) and place not in places:
                places.append(place)
        self.send_json({'dir': folder, 'parent': None if parent == folder else parent, 'dirs': sorted(dirs, key=natural), 'files': sorted(files, key=natural), 'places': places})

    def do_POST(self):
        if not self.allowed():
            return
        url = urllib.parse.urlsplit(self.path)
        path = url.path
        match = re.match(r'^/api/track/live/([^/]+)/frame$', path)
        if match:
            return self.live_frame(match.group(1), urllib.parse.parse_qs(url.query))
        data = self.body()
        if path == '/api/track/current':
            wanted = data.get('id')
            if wanted is not None and not (isinstance(wanted, str) and SAFE.match(wanted) and os.path.exists(os.path.join(TRACKS, wanted, 'track.json'))):
                return self.fail(404, 'No such course.')
            save_state(current=wanted)
            return self.send_json({'current': wanted})
        if path == '/api/track/open':
            return self.open_recording(data)
        if path == '/api/track/live/start':
            return self.live_start(data)
        match = re.match(r'^/api/track/track/([^/]+)/gates$', path)
        if match:
            track_id = match.group(1)
            if not SAFE.match(track_id) or not os.path.exists(os.path.join(TRACKS, track_id, 'track.json')):
                return self.fail(404, 'No such course.')
            busy = running()
            if busy:
                return self.fail(409, f"Still working on {busy['name']}.", job=busy['id'])
            times = [float(t) for t in data.get('times', []) if isinstance(t, (int, float)) and math.isfinite(t) and t >= 0][:200]
            job = new_job('gates', str((track_summary(track_id, False) or {}).get('name') or track_id), track_id=track_id, message='placing the gates')
            run(job, ['gates', os.path.join(TRACKS, track_id), ','.join(str(t) for t in times)])
            return self.send_json({'job': job['id'], 'kind': 'gates'})
        self.fail(404, 'Not found.')

    def open_recording(self, data):
        """Opening a recording: it builds a course when there is none (or one is asked for), else it is followed on the current one."""
        file = os.path.abspath(data['path']) if isinstance(data.get('path'), str) and data['path'] else ''
        if not file or not os.path.isfile(file) or not VIDEO.search(file):
            return self.fail(400, 'That is not a recording that can be opened.')
        busy = running()
        if busy:
            return self.fail(409, f"Still working on {busy['name']}.", job=busy['id'])
        current = state().get('current')
        have_course = bool(current and os.path.exists(os.path.join(TRACKS, current, 'track.json')))
        build = data.get('mode') == 'build' or not have_course
        video_key = key_of(file)
        workdir = os.path.join(VIDEOS, video_key)
        save_state(lastDir=os.path.dirname(file))
        name = os.path.basename(file)
        if build:
            track_id = 't' + format(int(time.time() * 1000), 'x')
            job = new_job('build', name, video_key, track_id)
            run(job, ['build', file, workdir, os.path.join(TRACKS, track_id)], lambda: save_state(current=track_id))
            return self.send_json({'job': job['id'], 'kind': 'build'})
        job = new_job('follow', name, video_key, current)
        before = read_json(os.path.join(workdir, 'follow.json'))
        course = read_json(os.path.join(TRACKS, current, 'track.json')) or {}
        if before and before.get('track') == current and before.get('rev', 0) == course.get('rev', 0) and data.get('again') is not True:
            # followed on this course, as it is now, already: nothing to do
            job['state'] = 'done'
            job['progress'] = 1
            jobs[job['id']] = job
            return self.send_json({'job': job['id'], 'kind': 'follow'})
        run(job, ['follow', file, workdir, os.path.join(TRACKS, current)])
        self.send_json({'job': job['id'], 'kind': 'follow'})

    def live_start(self, data):
        """
        A recording that is followed live: it is played at once, and where the quad is, is worked out
        from the frames as they are played (the page sends them). Nothing is looked through beforehand.
        """
        from . import live, pipeline, video

        file = os.path.abspath(data['path']) if isinstance(data.get('path'), str) and data['path'] else ''
        if not file or not os.path.isfile(file) or not VIDEO.search(file):
            return self.fail(400, 'That is not a recording that can be opened.')
        current = state().get('current')
        if not current or not os.path.exists(os.path.join(TRACKS, current, 'track.json')):
            return self.fail(409, 'There is no course to follow it on yet.')
        save_state(lastDir=os.path.dirname(file))
        name = os.path.basename(file)
        try:
            info = video.probe(file)
        except Exception:
            return self.fail(400, 'This recording cannot be read.')
        watch = file
        if not info.get('plays'):
            # the browser cannot play it as it is: a copy is made first (the only thing that has to wait)
            workdir = os.path.join(VIDEOS, key_of(file))
            watch = os.path.join(workdir, 'preview.mp4')
            if not os.path.exists(watch):
                busy = running()
                if busy:
                    return self.fail(409, f"Still working on {busy['name']}.", job=busy['id'])
                job = new_job('preview', name, message='making a copy the browser can play')
                run(job, ['preview', file, workdir])
                return self.send_json({'job': job['id'], 'kind': 'preview'})
        with model_lock:
            course = course_for_live(current)
        track = course['track']
        session_id = secrets.token_hex(6)
        sessions[session_id] = {
            'video': watch,
            'follower': live.LiveFollower(course['ref_desc'], course['ref_place'], track['period'], track['start'], track.get('gates', [])),
            'describer': live.FrameDescriber(pipeline.FAST[0], pipeline.FAST[1], course['keep']),
            'lock': threading.Lock(),
            'frames': 0,
        }
        while len(sessions) > 8:  # feeds that were left behind
            sessions.pop(next(iter(sessions)))
        self.send_json({'session': session_id, 'video': f'/api/track/live/{session_id}/video', 'crop': course['crop'], 'width': pipeline.FAST[1], 'name': name, 'path': file, 'track': current})

    def live_frame(self, session_id, query):
        """One frame of a feed (a JPEG of the camera picture) and its time: where the quad is now."""
        session = sessions.get(session_id)
        if not session:
            return self.fail(404, 'No such feed.')
        jpeg = self.raw_body()
        try:
            t = float((query.get('t') or ['0'])[0])
        except ValueError:
            t = 0.0
        if not jpeg:
            return self.fail(400, 'No picture.')
        started = time.time()
        try:
            desc = looker.submit(session['describer'].describe, jpeg).result()
        except Exception:
            return self.fail(400, 'The picture could not be read.')
        with session['lock']:
            if (query.get('reset') or ['0'])[0] == '1':
                session['follower'].reset()
            now = session['follower'].push(desc, t)
            session['frames'] += 1
        self.send_json({**now, 't': t, 'ms': round((time.time() - started) * 1000)})

    def do_DELETE(self):
        if not self.allowed():
            return
        match = re.match(r'^/api/track/track/([^/]+)$', urllib.parse.urlsplit(self.path).path)
        if not match or not SAFE.match(match.group(1)):
            return self.fail(404, 'No such course.')
        shutil.rmtree(os.path.join(TRACKS, match.group(1)), ignore_errors=True)
        if state().get('current') == match.group(1):
            save_state(current=None)
        self.send_json({'ok': True})


def main():
    parser = argparse.ArgumentParser(description='FPV Track: the course from a DVR recording, and flights followed on it.')
    parser.add_argument('--port', type=int, default=int(os.environ.get('PORT') or 3100), help='first port to try (the next free one is used)')
    parser.add_argument('--open', action='store_true', help='open the page in the browser')
    options = parser.parse_args()
    os.makedirs(VIDEOS, exist_ok=True)
    os.makedirs(TRACKS, exist_ok=True)
    server = None
    for port in range(options.port, options.port + 20):
        try:
            server = ThreadingHTTPServer(('127.0.0.1', port), Handler)
            break
        except OSError:
            continue
    if server is None:
        sys.exit(f'No free port from {options.port} on.')
    server.daemon_threads = True

    def stop(*_):
        for child in list(children):
            child.terminate()
        os._exit(0)

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    url = f'http://localhost:{server.server_address[1]}'
    print(f'[fpv-track] running at {url}', flush=True)
    print(f'[fpv-track] results are kept in {DATA}', flush=True)
    print('[fpv-track] press Ctrl+C to stop', flush=True)
    if not shutil.which('ffmpeg') or not shutil.which('ffprobe'):
        print('[fpv-track] ffmpeg is not installed: no recording can be read without it (sudo apt install ffmpeg)', flush=True)
    threading.Thread(target=warm_up, daemon=True).start()
    if options.open:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    server.serve_forever()


if __name__ == '__main__':
    main()
