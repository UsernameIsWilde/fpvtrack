"""Where the camera was, worked out from the picture alone (structure from motion, COLMAP)."""

import os

import numpy as np


def _pose(image):
    pose = image.cam_from_world
    return pose() if callable(pose) else pose


def reconstruct(images_dir, mask_path, pairs, width, height, workdir, report=lambda p, m: None):
    """
    The camera's position for every frame in `images_dir`. `pairs`: (name, name) of frames that show
    the same thing (neighbours in time, and the same place a lap later).
    Returns {name: (position, the direction that is "up" for the camera)}.
    """
    import pycolmap

    os.makedirs(workdir, exist_ok=True)
    db = os.path.join(workdir, 'colmap.db')
    model = os.path.join(workdir, 'model')
    done = os.path.join(workdir, 'done')
    names = sorted(f for f in os.listdir(images_dir) if f.endswith('.jpg'))
    if not os.path.exists(done):
        # A database from a run that was stopped is carried on with: frames whose landmarks are
        # there already, and pairs that are matched already, are not done again.
        reader = pycolmap.ImageReaderOptions()
        # an FPV camera: a fisheye of about 130 degrees across; the exact lens is worked out along the way
        reader.camera_model = 'OPENCV_FISHEYE'
        focal = 0.4375 * width
        reader.camera_params = f'{focal},{focal},{width / 2},{height / 2},0,0,0,0'
        if mask_path:
            reader.camera_mask_path = mask_path
        extraction = pycolmap.FeatureExtractionOptions()
        extraction.sift.max_num_features = 3000
        report(0.02, 'finding landmarks in the frames')
        pycolmap.extract_features(db, images_dir, camera_mode=pycolmap.CameraMode.SINGLE, reader_options=reader, extraction_options=extraction, device=pycolmap.Device.cpu)
        pair_file = os.path.join(workdir, 'pairs.txt')
        with open(pair_file, 'w') as f:
            for a, b in pairs:
                f.write(f'{a} {b}\n')
        report(0.3, 'matching the landmarks between frames')
        pairing = pycolmap.ImportedPairingOptions()
        pairing.match_list_path = pair_file
        pycolmap.match_image_pairs(db, pairing_options=pairing, device=pycolmap.Device.cpu)
        os.makedirs(model, exist_ok=True)
        options = pycolmap.IncrementalPipelineOptions()
        options.min_num_matches = 12
        options.ba_refine_focal_length = True
        options.ba_refine_extra_params = True
        options.multiple_models = True
        placed = [0]

        def next_image():
            placed[0] += 1
            report(0.5 + 0.5 * min(1.0, placed[0] / max(1, len(names))), f'working out where the camera was ({placed[0]} of {len(names)} frames)')

        report(0.5, 'working out where the camera was')
        try:
            pycolmap.incremental_mapping(db, images_dir, model, options=options, next_image_callback=next_image)
        except TypeError:
            pycolmap.incremental_mapping(db, images_dir, model, options=options)
        open(done, 'w').close()

    best = None
    for sub in sorted(os.listdir(model)) if os.path.isdir(model) else []:
        try:
            rec = pycolmap.Reconstruction(os.path.join(model, sub))
        except Exception:
            continue
        if best is None or rec.num_reg_images() > best.num_reg_images():
            best = rec
    if best is None:
        return {}, None
    out = {}
    for image in best.images.values():
        if not image.has_pose:
            continue
        rotation = np.array(_pose(image).rotation.matrix())
        # the camera's own "up" (its picture's y axis points down), as a direction in the world
        out[image.name] = (np.array(image.projection_center()), rotation.T @ np.array([0.0, -1.0, 0.0]))
    camera = next(iter(best.cameras.values()))
    return out, {'model': str(camera.model), 'params': [float(v) for v in camera.params], 'frames': len(out), 'of': len(names), 'points': int(best.num_points3D())}


def from_above(centers, ups):
    """
    The positions seen from above: (x, y) with y growing downwards as on a screen, and the height.
    "Above" is the side the cameras' up directions point to, so the course is not drawn mirrored.
    """
    mid = np.median(centers, axis=0)
    _, _, vt = np.linalg.svd(centers - mid, full_matrices=False)
    up = ups.mean(axis=0)
    up /= np.linalg.norm(up) + 1e-12
    normal = vt[2]
    if abs(float(normal @ up)) < 0.4:
        normal = up  # the flight is not flat enough to tell the ground from it: the cameras' up is taken
    if normal @ up < 0:
        normal = -normal
    e1 = vt[0] - (vt[0] @ normal) * normal
    e1 /= np.linalg.norm(e1) + 1e-12
    e2 = np.cross(normal, e1)
    rel = centers - mid
    return np.stack([rel @ e1, -(rel @ e2)], axis=1), rel @ normal


def closed_line(points, count=400):
    """One lap's positions as a closed, evenly spaced line: its end is brought onto its start, and it is smoothed a little."""
    p = np.array(points, dtype=np.float64)
    n = len(p)
    gap = p[0] - p[-1]
    tail = max(2, int(0.12 * n))
    for k in range(tail):
        p[n - tail + k] += gap * ((k + 1) / (tail + 1))
    # smoothing round the ring
    kernel = np.array([1, 2, 3, 2, 1], dtype=np.float64)
    kernel /= kernel.sum()
    padded = np.concatenate([p[-2:], p, p[:2]])
    smooth = np.stack([np.convolve(padded[:, c], kernel, mode='valid') for c in range(2)], axis=1)
    ring = np.concatenate([smooth, smooth[:1]])
    seg = np.linalg.norm(np.diff(ring, axis=0), axis=1)
    cum = np.concatenate([[0], np.cumsum(seg)])
    at = np.linspace(0, cum[-1], count, endpoint=False)
    return np.stack([np.interp(at, cum, ring[:, c]) for c in range(2)], axis=1)


def places_on(line, points):
    """The place (0..1) on the closed line nearest to each point, following the line: a point is looked for near where the one before it was."""
    n = len(line)
    out = np.zeros(len(points))
    last = None
    for i, p in enumerate(points):
        d = np.linalg.norm(line - p, axis=1)
        if last is None:
            j = int(d.argmin())
        else:
            window = (np.arange(-int(0.06 * n), int(0.25 * n)) + last) % n
            j = int(window[d[window].argmin()])
            if d[j] > 2.5 * d.min() + 1e-9 and d.min() < 0.02 * np.ptp(line, axis=0).max():
                j = int(d.argmin())  # clearly somewhere else on the line
        out[i] = j / n
        last = j
    return out
