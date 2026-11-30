"""
Command line of the track builder. Progress goes to standard output, one JSON object a line:
  {"progress": 0.31, "message": "..."}   while it works
  {"done": true, ...}                     at the end
  {"error": "..."}                        if it could not be done

  python -m fpvtrack.cli build  <recording> <workdir> <trackdir>
  python -m fpvtrack.cli follow <recording> <workdir> <trackdir>
  python -m fpvtrack.cli gates  <trackdir> <seconds,seconds,...>
  python -m fpvtrack.cli prepare <recording> <workdir>
  python -m fpvtrack.cli preview <recording> <workdir>
"""

import json
import sys
import time


def main(argv):
    last = [0.0, '']

    def emit(progress, message):
        now = time.time()
        if message != last[1] or now - last[0] > 0.5:
            last[0], last[1] = now, message
            print(json.dumps({'progress': round(float(progress), 4), 'message': message}), flush=True)

    try:
        from . import pipeline

        command = argv[1]
        if command == 'build':
            track, own = pipeline.build(argv[2], argv[3], argv[4], emit)
            print(json.dumps({'done': True, 'track': track['id'], 'laps': len(own['laps'])}), flush=True)
        elif command == 'follow':
            own = pipeline.follow_recording(argv[2], argv[3], argv[4], emit)
            print(json.dumps({'done': True, 'laps': len(own['laps'])}), flush=True)
        elif command == 'prepare':
            # everything a recording needs before it can be followed, without a course: useful ahead of time
            stages = pipeline.Stages(emit, {'layout': 0.05, 'frames': 0.3, 'describe': 0.65})
            pipeline._prepare(argv[2], argv[3], stages)
            print(json.dumps({'done': True}), flush=True)
        elif command == 'preview':
            pipeline.make_preview(argv[2], argv[3], emit)
            print(json.dumps({'done': True}), flush=True)
        elif command == 'gates':
            times = [float(v) for v in argv[3].split(',') if v.strip()] if len(argv) > 3 else []
            track = pipeline.set_gates(argv[2], times)
            print(json.dumps({'done': True, 'gates': len(track['gates'])}), flush=True)
        else:
            raise RuntimeError(f'unknown command {command}')
    except Exception as error:  # the caller shows this to the user
        print(json.dumps({'error': str(error) or error.__class__.__name__}), flush=True)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
