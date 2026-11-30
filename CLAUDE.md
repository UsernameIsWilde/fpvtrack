# FPV Track: notes for whoever works on this next

This file is the project's memory: what it is for, how it got to its present
shape, what was measured, and what is still open. `README.md` is for people who
use the tool; this is for people (and assistants) who change it.

## What the owner wants

The end goal is a race tool: during a race, watch the DVR feeds of **four
pilots live** and show, for each, **how many percent of the track they have
flown**, with the gates as checkpoints and the pilot's position on the track.

Standing requirements, in the owner's words over the course of the work:

- A **2D top view** of the track is enough. No 3D.
- The track is **built from the first recording(s)**; every later recording or
  feed is then **followed on it**.
- A recording that is followed must **not be preprocessed**. It has to open at
  once, like a live stream from the quad's camera, and the position has to be
  worked out from the frames as they play. (Only the recording a track is built
  from may take long.)
- The interface must be **simple**: the video, the track beside it, the
  progress. Nothing "advanced". This is why the project is separate from the
  one it grew out of.
- The **start line is at the take-off place by default**. An attempt to put it
  half a lap further on (it gives cleaner lap times) was rejected.
- Real time and four pilots are **not constraints of the development machine**:
  it is a weak laptop, the race computer will be stronger. But the design has
  to be one that can run live.
- **Everything written in the project is in English**: code, comments, UI
  text, documentation, commit messages. (Conversation with the owner is in
  Lithuanian.)

## How it got here

1. **Started inside another project** (FPV Rate Calculator, a browser tool that
   measures a quad's rotation rates from DVR by optical flow). The first
   attempts at "track progress" reused that: the rotation rates of a lap are a
   pattern, a flight on the same track repeats it, so the place in the lap can
   be followed by matching the pattern (a Viterbi walk round a model lap).
2. **That approach failed in practice.** In a test harness on real 90 fps
   recordings it gave correct lap times, but only when every frame was measured
   (at 30 fps it fell apart: fast rotation between two sparse frames cannot be
   block-matched), the per-frame cost was about 30 ms, and in the owner's
   browser it never produced a usable track. It also follows the pilot's hands,
   not the place, so the track's shape was only a guess and a different pilot
   was a risk.
3. **Switched to vision.** Two feasibility tests on the real recordings decided
   it: structure from motion (COLMAP) placed 623 of 623 frames of two laps with
   the laps 1.5 % of the course's size apart; and image descriptors with a walk
   round the lap followed two other flights, recorded at sunset where the track
   was built in daylight, with lap times within 0.3 s of the race timer.
4. **Rebuilt as this standalone project**: Python only, no Node, no build step.
5. **Following was made live** after the owner pointed out that preprocessing
   the second recording misses the point. The page now plays the file at once
   and sends its frames to the server as they play.

## How it works

Two phases with very different budgets.

**Build** (`fpvtrack/pipeline.py: build`), once per track, slow:

1. `video.find_layout`: where the camera picture is in the frame (black bars
   out; a bar is dark *most of the time over most of its length*, because
   recorders draw OSD into bars) and the OSD mask (pixels that do not change
   between two consecutive frames while the picture moves).
2. `video.extract`: 10 fps small frames (480 px wide, picture only) and, only
   if the browser cannot play the file as it is, a preview copy.
3. `describe.describe`: one descriptor per frame, ResNet-50 (torchvision
   ImageNet weights), GeM-pooled layer3 + layer4, L2-normalised, OSD painted
   over first.
4. `laps.flight_span` / `laps.find_laps`: take-off and landing from how much a
   frame differs from the one before; the lap time from where each moment was
   seen before (sequence-smoothed self-similarity); two consecutive laps.
5. `sfm.reconstruct`: COLMAP via pycolmap on those two laps at 15 fps, 960 px,
   one `OPENCV_FISHEYE` camera, OSD as camera mask. Pairs are given explicitly:
   12 neighbours in time, plus the same place one lap later (±6 frames).
6. `sfm.from_above`, `closed_line`, `places_on`: the camera centres seen from
   above (oriented by the cameras' up vectors so the view is not mirrored), the
   first lap closed into a 400-point line, each frame's place 0..1 on it.
7. Every frame of the whole flight gets its place by following the flight on
   those two laps; those frames, described with the small network, are the
   reference that live following compares against.

**Follow, live** (`fpvtrack/live.py`), per frame, fast:

- The page captures the current video frame (cropped to the camera picture,
  224 px wide, JPEG) and POSTs it with its timestamp. One frame in flight at a
  time, at most ten a second.
- `FrameDescriber`: ResNet-18 at 224 px. `LiveFollower.push`: likeness to every
  place of the lap, then one step of a walk round the lap (min-sum Viterbi,
  forward only): stay or move on, priced by how far the time since the last
  frame makes likely; never back. Standing is detected from frame-to-frame
  change and makes the walk wait. The place is reported once it stands out
  from places elsewhere on the lap for four frames in a row.
- The crop and OSD mask for a live feed are taken from the recording the track
  was built from: a live feed cannot be sampled ahead of time.

`follow.follow` does the same over a whole recording at once with the large
network. It is used inside `build` and from the command line; the live follower
is measured against it (`python -m fpvtrack.bench_live`).

## Files

```
fpvtrack/server.py    stdlib HTTP server: the page, jobs (subprocesses of cli), live sessions
fpvtrack/web/index.html  the whole page: vanilla JS, no dependencies
fpvtrack/pipeline.py  build, follow_recording, set_gates, recount, live_setup, make_preview
fpvtrack/video.py     ffprobe/ffmpeg: probe, layout, frame extraction
fpvtrack/describe.py  descriptors (resnet50 for building, resnet18 for following)
fpvtrack/laps.py      flight span, lap finding
fpvtrack/sfm.py       COLMAP reconstruction, top view, the course's line
fpvtrack/follow.py    offline following (whole recording), laps and progress
fpvtrack/live.py      live following (frame by frame)
fpvtrack/cli.py       build | follow | gates | prepare | preview, progress as JSON lines
fpvtrack/bench_live.py  measurement tool, not part of the product
tests/test_core.py    unit tests on made-up flights (no recording needed)
```

Data lives in `~/.cache/fpv-track` (`FPV_TRACK_DIR`): `videos/<key>/` per
recording (key = sha1 of path, size, mtime), `tracks/<id>/` per track
(`track.json`, reference descriptors), `state.json` (track in use, last
folder). `track.json` carries a `rev` that grows when the start line or gates
move; a `follow.json` remembers the `rev` it was computed for.

## Running and checking

```bash
./run.sh                                   # sets up .venv on first run, serves on :3100
.venv/bin/python -m unittest discover -s tests
```

What has worked for verifying changes end to end:

- A **headless Chrome** driven by puppeteer-core, clicking through the real
  page with real recordings, reading `data-testid` elements. Needs
  `--autoplay-policy=no-user-gesture-required` and the background-throttling
  flags off. Elements are hidden with the `hidden` attribute, not removed, so
  tests must select `:not([hidden])`.
- For the algorithms, a script that loads cached descriptors from the data
  folder and runs `follow` / `LiveFollower` on them: seconds instead of minutes.
- Ground truth: the test recordings carry a race timer's lap times in their
  OSD. The recordings themselves are kept outside the repository.

## What was measured (real 90 fps HDZero recordings, same pilot, same track)

| | |
| --- | --- |
| SfM, two laps | 621 of 621 frames placed, about 110 k points |
| The two laps against each other | 1.5 % of the course's size apart (median) |
| Lap times, recording the track was built from | within 0.35 s of the timer |
| Lap times, two other flights, offline | within 0.3 s |
| Same, live at 10 fps (224 px, ResNet-18) | within 0.35 s; place known 0.5-2 s after take-off |
| Same, live at 3.3 fps | within 0.5 s; place known 2-7 s after take-off |
| Live at 2.5 fps and fewer | place found late (10 s and more), laps lost |
| Build time on the development laptop | 45-60 min for a 139 s recording |

Lap times above are with the start line at the race timer's gate. With the
default line at the take-off place the first and last lap are rough.

## Known problems and open work

- **Not live for real yet.** One feed, from a file that plays. Camera or
  capture-card feeds and four pilots at once are the next step. The server
  already takes frames over HTTP per session; what is missing is capture in the
  page (`getUserMedia`), four sessions side by side, and a faster describer
  (batching the four pilots' frames into one forward pass; ONNX/OpenVINO or a
  GPU).
- **No "off the course" state.** After the flight ends (the quad flies off and
  lands) the follower can count a lap that was not flown.
- **A different pilot on the same track has never been tried.** All test
  recordings are of one pilot.
- **Gates are marked by hand** (`G` on the recording the track was built from).
  Finding them in the picture or in the SfM point cloud is not done.
- **The track is built from two laps**, and its scale in metres is unknown.
- The **crop and OSD mask of a live feed** are assumed to be those of the
  recording the track was built from. A pilot with another OSD layout would
  need the mask learned on the fly.
- Lap times are quantised by the frame rate (0.1 s and worse).
- Non-H.264 files need a preview transcode before they can be followed.

## Things that cost time and should not again

- **Call the network from one thread only.** `ThreadingHTTPServer` answers each
  request on a new thread; all inference goes through the single-thread
  `looker` executor in `server.py`.
- **A stale server serving a new page** produced a bare "Not found." for the
  owner. The page now checks `state.api` against the number it needs; bump
  `API` in `server.py` and the check in `index.html` together whenever the
  page starts using a new route.
- **Two instances** can run at once (the second takes the next port). They
  share the data folder but not their jobs or live sessions. Do not leave a
  test instance running on the default port.
- **The development laptop throttles**: an i7-10510U that drops to 1.1 GHz
  under sustained load. ResNet-18 at 224 px goes from 26 ms to 80-130 ms a
  frame within seconds. Timings taken on it are a lower bound on any real
  machine, and they vary by 3-5x with how long it has been busy.
- **Long jobs must be detached** (`setsid nohup ... < /dev/null &`) or they die
  with the shell that started them. COLMAP carries on from its database when
  restarted (`sfm.reconstruct` does not delete it).
- `pkill -f` / `pgrep -f` with a pattern that also occurs in the command line
  being run kills that shell. Match by PID (from `ss -ltnp`) instead.
- `flight_span` thresholds must be relative: the two networks' descriptors
  change by very different amounts per frame (0.1 vs 0.04 in flight).
- Third-party model repositories fetched through `torch.hub` are blocked in
  this environment; only torchvision's own weights are used.
