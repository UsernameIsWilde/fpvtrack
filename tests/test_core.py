"""The parts that need no recording: following a made-up flight, counting its laps, the course's line."""

import unittest

import numpy as np

from fpvtrack.follow import follow, laps_from, likeness, walk
from fpvtrack.laps import find_laps, flight_span
from fpvtrack.live import LiveFollower
from fpvtrack.sfm import closed_line, from_above, places_on

FPS = 10.0


def look(place, rng=None, noise=0.0):
    """What a made-up course looks like at a place: a descriptor that changes smoothly round the lap and is unlike elsewhere."""
    k = np.arange(1, 25)
    v = np.concatenate([np.cos(2 * np.pi * k * place) / k**0.5, np.sin(2 * np.pi * k * place) / k**0.5])
    if rng is not None and noise:
        v = v + rng.normal(0, noise, len(v))
    return v / np.linalg.norm(v)


def flight(lap_times, stand=3.0, start=0.0, seed=1, noise=0.03):
    """Standing, then laps of the given lengths. Returns the descriptors and the true place at every frame (NaN while standing)."""
    rng = np.random.default_rng(seed)
    desc, truth = [], []
    still = look(start)
    for _ in range(int(stand * FPS)):
        desc.append(still + rng.normal(0, 0.002, len(still)))
        truth.append(np.nan)
    for seconds in lap_times:
        n = int(round(seconds * FPS))
        for i in range(n):
            place = (start + i / n) % 1.0
            desc.append(look(place, rng, noise))
            truth.append(place)
    d = np.array(desc)
    return d / np.linalg.norm(d, axis=1, keepdims=True), np.array(truth)


class Following(unittest.TestCase):
    def setUp(self):
        self.ref_desc = np.array([look(p) for p in np.linspace(0, 1, 400, endpoint=False)])
        self.ref_place = np.linspace(0, 1, 400, endpoint=False)

    def test_a_flight_is_followed_round_the_course(self):
        desc, truth = flight([20.0, 22.0, 19.0], start=0.3)
        result = follow(desc, FPS, self.ref_desc, self.ref_place, 20.0)
        self.assertAlmostEqual(result['start'] / FPS, 3.0, delta=1.0)
        flying = ~np.isnan(truth)
        off = np.abs((result['place'][flying] - truth[flying] + 0.5) % 1.0 - 0.5)
        self.assertLess(np.nanmedian(off), 0.01)
        self.assertLess(np.nanpercentile(off, 95), 0.03)
        self.assertTrue(np.all(np.isnan(result['place'][: int(2.0 * FPS)])), 'no place while the quad stands')

    def test_laps_are_timed_at_the_start_line(self):
        desc, _ = flight([20.0, 22.0, 19.0], start=0.3)
        result = follow(desc, FPS, self.ref_desc, self.ref_place, 20.0)
        # the line is at 0.5: first passed 0.2 of the first lap after take-off
        passes, laps, progress = laps_from(result, FPS, 0.5)
        self.assertEqual(len(passes), 3)
        self.assertAlmostEqual(passes[0], 3.0 + 0.2 * 20.0, delta=0.4)
        self.assertAlmostEqual(laps[0]['time'], 0.8 * 20.0 + 0.2 * 22.0, delta=0.4)
        self.assertAlmostEqual(laps[1]['time'], 0.8 * 22.0 + 0.2 * 19.0, delta=0.4)
        flying = ~np.isnan(progress)
        self.assertLess(progress[flying][0], 0, 'before the first pass the lap has not begun')
        self.assertTrue(np.all(np.diff(progress[flying]) >= -1e-9), 'progress never goes back')
        self.assertAlmostEqual(progress[flying][-1], 2.0 + 0.8, delta=0.05)

    def test_the_walk_does_not_jump_to_a_frame_that_looks_like_elsewhere(self):
        desc, truth = flight([20.0, 20.0], stand=0.0)
        # ten frames in a row look like the other side of the course (a look at the sky, a gate across the picture)
        for i in range(100, 110):
            desc[i] = look((truth[i] + 0.5) % 1.0)
        like = likeness(desc, self.ref_desc, self.ref_place, 200)
        path, _ = walk(like)
        off = np.abs((path / 200 - truth + 0.5) % 1.0 - 0.5)
        self.assertLess(off[95:115].max(), 0.06)


class Live(unittest.TestCase):
    """Frame by frame, the place decided at once from the frames so far: as a live feed has to be followed."""

    def setUp(self):
        self.ref_place = np.linspace(0, 1, 200, endpoint=False)
        self.ref_desc = np.array([look(p) for p in self.ref_place])

    def test_a_feed_is_followed_frame_by_frame_also_when_frames_come_unevenly(self):
        desc, truth = flight([20.0, 22.0, 19.0], start=0.3)
        rng = np.random.default_rng(4)
        for label, picks in (('ten a second', np.arange(len(desc))), ('three to ten a second', np.cumsum(rng.integers(1, 4, len(desc))))):
            follower = LiveFollower(self.ref_desc, self.ref_place, 20.0, 0.5)
            off, first = [], None
            for i in picks[picks < len(desc)]:
                state = follower.push(desc[i], i / FPS)
                if i < 2.0 * FPS:
                    self.assertEqual(state['status'], 'standing' if i > 0 else state['status'], label)
                if state['status'] == 'tracking' and not np.isnan(truth[i]):
                    first = first if first is not None else i / FPS
                    off.append(abs((state['place'] - truth[i] + 0.5) % 1.0 - 0.5))
            self.assertIsNotNone(first, label)
            self.assertLess(first, 3.0 + 3.0, f'{label}: the place is known {first - 3.0:.1f} s after take-off')
            self.assertLess(np.median(off), 0.02, label)
            laps = follower.state()['laps']
            self.assertEqual(len(laps), 2, label)
            self.assertAlmostEqual(laps[0]['time'], 0.8 * 20.0 + 0.2 * 22.0, delta=0.6, msg=label)
            self.assertAlmostEqual(laps[1]['time'], 0.8 * 22.0 + 0.2 * 19.0, delta=0.6, msg=label)

    def test_playing_from_another_moment_starts_anew(self):
        desc, _ = flight([20.0, 20.0], stand=0.0)
        follower = LiveFollower(self.ref_desc, self.ref_place, 20.0, 0.5)
        for i in range(250):
            follower.push(desc[i], i / FPS)
        self.assertEqual(len(follower.state()['passes']), 1)
        follower.push(desc[20], 2.0)  # the recording is moved back to its beginning
        self.assertEqual(follower.state()['passes'], [])


class Laps(unittest.TestCase):
    def test_the_lap_time_and_two_laps_in_a_row_are_found(self):
        desc, _ = flight([25.0, 22.0, 20.5, 20.0, 21.0])
        start, end = flight_span(desc, FPS)
        found = find_laps(desc, FPS, start, end)
        self.assertIsNotNone(found)
        self.assertAlmostEqual(found['period'], 21.0, delta=2.5)
        first = (found['b'] - found['a']) / FPS
        second = (found['c'] - found['b']) / FPS
        self.assertTrue(19 < first < 26 and 19 < second < 26, f'two laps of {first} and {second} s')

    def test_a_flight_that_never_comes_back_has_no_laps(self):
        rng = np.random.default_rng(3)
        walk_ = np.cumsum(rng.normal(0, 0.05, (700, 48)), axis=0) + rng.normal(0, 1, 48)
        desc = walk_ / np.linalg.norm(walk_, axis=1, keepdims=True)
        self.assertIsNone(find_laps(desc, FPS, 0, len(desc)))


class Course(unittest.TestCase):
    def test_a_lap_becomes_a_closed_even_line(self):
        t = np.linspace(0, 2 * np.pi, 180, endpoint=False)
        lap = np.stack([40 * np.cos(t) + 6 * np.cos(3 * t), 25 * np.sin(t)], axis=1)
        lap[-10:] += np.linspace(0, 1, 10)[:, None] * np.array([1.5, -1.0])  # the lap does not quite end where it began
        line = closed_line(lap, 400)
        self.assertEqual(line.shape, (400, 2))
        steps = np.linalg.norm(np.diff(np.concatenate([line, line[:1]]), axis=0), axis=1)
        self.assertLess(steps.max() / steps.mean(), 1.6, 'evenly spaced, also across the join')
        places = places_on(line, lap[::5])
        turned = np.sum((np.diff(places) + 0.5) % 1.0 - 0.5)
        self.assertAlmostEqual(turned, 35 / 36, delta=0.03)

    def test_the_view_from_above_is_not_mirrored(self):
        # a left-hand circle on the ground, cameras upright: seen from above it turns anticlockwise,
        # which on a screen (y downwards) is: x to the right, then y getting smaller
        t = np.linspace(0, 2 * np.pi, 60, endpoint=False)
        for up in (np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.0, -1.0])):
            sign = up[2]
            centers = np.stack([np.cos(t), sign * np.sin(t), np.zeros_like(t)], axis=1) + 0.01 * np.sin(5 * t)[:, None] * up
            flat, height = from_above(centers, np.tile(up, (len(t), 1)))
            area = 0.5 * np.sum(flat[:, 0] * np.roll(flat[:, 1], -1) - np.roll(flat[:, 0], -1) * flat[:, 1])
            self.assertLess(area, 0, 'anticlockwise from above = negative area with y downwards')
            self.assertLess(np.ptp(height), 0.05)


if __name__ == '__main__':
    unittest.main()
