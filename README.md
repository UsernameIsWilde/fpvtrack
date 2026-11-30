# FPV Track

Builds the course a quad flew from its DVR recording, and follows other flights
on that course: a marker on a top view of the course, the lap, and the share of
the lap flown.

Everything runs on your own computer. Recordings are read where they are;
nothing is uploaded.

## Run it

```bash
./run.sh
```

The first start sets up the Python packages (a few minutes); after that it
starts at once and opens `http://localhost:3100`. Stop it with `Ctrl+C`.

| Needed | Why | Debian / Ubuntu |
| --- | --- | --- |
| Python 3.10 or newer, with venv | runs everything | `sudo apt install python3 python3-venv` |
| ffmpeg | reads the recordings | `sudo apt install ffmpeg` |

`./run.sh --no-open` does not open a browser window, `./run.sh --port 8080` uses
another port.

## Use it

1. **Open DVR** and pick a recording in which the course is flown at least three
   times. With no course yet, the course is built from it. This takes a long
   while (on a laptop, about an hour for a two-minute recording) and is done
   once; the page can be closed and opened again meanwhile.
2. **Open DVR** again and pick another recording of the same course. It plays at
   once and is followed **live**: nothing of it is looked through beforehand.
   A few times a second the frame the video shows is sent to the local server,
   which answers with where the quad is, from that frame and the ones before
   it. A marker moves round the course, the bar shows how much of the lap is
   flown, and the laps are timed, as they would be for a camera feed. The status
   line says how many frames a second are looked at and how long each takes.
3. **Gates:** open the recording the course was built from and press `G` (or
   *Gate here*) when the quad flies through a gate. The first gate you mark is
   the start line; the gates then show on the course and on the bar for every
   recording.
4. **New course** forgets which course is in use: the next recording you open
   builds a new one. *Build a new course from this recording* does the same for
   the recording on screen.

`Space` plays and pauses.

## How it works

**Building the course** (`build`):

1. Where the camera picture is inside the frame is found (black bars are left
   out), and what in it is OSD: a pixel that does not change from one frame to
   the very next while the picture around it moves.
2. Ten frames a second are each turned into a descriptor, a list of numbers that
   is alike for two frames of the same place (a standard image network).
3. The laps are found: every moment of the flight is looked for earlier in the
   flight, and the nearest time the same place was seen is one lap ago.
4. For two laps in a row the camera's real path is worked out from the picture
   (structure from motion, COLMAP): landmarks are found in the frames, matched
   between neighbouring frames and between the same place one lap apart, and
   the positions of camera and landmarks that explain all of it are solved for.
5. The first of the two laps, seen from above and closed, is the course. Every
   frame of the whole flight is then given its place on it.

**Following a flight live** (`fpvtrack/live.py`): each frame is described with a
small network (ResNet-18 at 224 pixels across) and compared with what every
place of the course looks like. A walk round the lap is kept that fits all
frames so far: from one frame to the next the quad stays or moves on, by about
as far as the time between the two frames lets it, and never goes back, so a
single frame that looks like somewhere else does not throw it off. While one
frame looks like the next, the quad stands and the walk waits. Where the camera
picture is in the frame and what in it is OSD is taken from the recording the
course was built from (a live feed cannot be looked through beforehand).

`follow` on the command line does the same over a whole recording at once, with
the larger network; it is what the live follower is measured against.

## What was measured

On real 90 fps HDZero race recordings (same pilot, same course) whose OSD shows
the race timer's lap times:

| | |
| --- | --- |
| Frames of the two laps placed by structure from motion | 621 of 621 |
| The two laps, how far apart they lie | 1.5 % of the course's size (median) |
| Lap times of the recording the course was built from | within 0.35 s of the timer |
| Lap times of two other flights (recorded at sunset, the course in daylight) | within 0.3 s of the timer |
| The same two flights followed live, ten frames a second | within 0.35 s of the timer; the place is known 0.5 to 2 s after take-off |
| ... at 3.3 frames a second | within 0.5 s of the timer; known 2 to 3 s after take-off |
| ... at 2.5 frames a second and fewer | the place is found late (10 s and more) |

## What it does not do (yet)

- **One feed, from a file.** Following is done the way a live feed needs it, but
  what is followed is a recording that plays; camera feeds and several pilots
  at once are not there yet. One frame takes 30 to 130 ms on a laptop processor
  (the longer the processor has been busy, the slower it gets), so a laptop
  follows one feed at 4 to 10 frames a second.
- After the flight ends (the quad flies off the course and lands) the follower
  can still count a lap that was not flown.
- A different pilot on the same course has not been tried.
- Gates are marked by hand; they are not found in the picture.
- The course is built from two laps, and its size in metres is not known (one
  camera cannot tell).
- Lap times are good to a few tenths of a second (ten frames a second).

## Files

```
run.sh               sets up the environment, starts the server
fpvtrack/server.py   the local server: the page, the jobs, their results
fpvtrack/web/        the page (one file, no build step)
fpvtrack/pipeline.py the two jobs: build a course, follow a recording
fpvtrack/video.py    reading a recording with ffmpeg; picture area and OSD
fpvtrack/describe.py what a frame looks like (descriptors)
fpvtrack/laps.py     where the flight is and where its laps are
fpvtrack/sfm.py      where the camera was (COLMAP), the course's line
fpvtrack/follow.py   the place on the course over a whole recording, laps and progress
fpvtrack/live.py     the same frame by frame, as a live feed needs it
fpvtrack/cli.py      the jobs from the command line
tests/               python -m unittest discover -s tests
CLAUDE.md            how the project got here, what was measured, what is open
```

Results are kept in `~/.cache/fpv-track` (`FPV_TRACK_DIR` to change): one folder
a recording (its frames, descriptors, a video the browser plays) and one a
course. Deleting that folder forgets everything.
