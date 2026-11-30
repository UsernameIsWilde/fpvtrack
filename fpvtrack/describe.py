"""What a frame looks like, as a list of numbers that is alike for two frames of the same place."""

import os
import time

import numpy as np
from PIL import Image

_models = {}
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
PAINT = (118, 116, 104)


def _load_model(name='resnet50'):
    """A standard image network from torchvision. 'resnet50' is what courses are built and followed with; 'resnet18' is a fifth of the work."""
    if name not in _models:
        import torch
        import torchvision

        if name == 'resnet18':
            net = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1).eval()
        else:
            net = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2).eval()
        body = torch.nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool, net.layer1, net.layer2, net.layer3)
        _models[name] = (torch, body, net.layer4)
    return _models[name]


def describe(frames_dir, keep_mask, out_path, report=lambda p, m: None, model='resnet50', width=None, timings=None):
    """
    One descriptor a frame, saved as a matrix (frames x numbers). `keep_mask`: an image, 0 where the
    frame shows OSD (painted over: the OSD is the same wherever the quad is), or None.
    """
    if os.path.exists(out_path):
        return np.load(out_path)
    torch, body, top = _load_model(model)
    files = sorted(f for f in os.listdir(frames_dir) if f.endswith('.jpg'))
    paint = None
    if keep_mask is not None:
        paint = np.asarray(keep_mask) == 0

    def load(name):
        a = np.asarray(Image.open(os.path.join(frames_dir, name)).convert('RGB'), dtype=np.uint8).copy()
        if paint is not None and paint.shape == a.shape[:2]:
            a[paint] = PAINT
        if width and width < a.shape[1]:
            a = np.asarray(Image.fromarray(a).resize((width, int(round(a.shape[0] * width / a.shape[1]))), Image.BILINEAR))
        return torch.from_numpy(((a.astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1))

    def pooled(x, p=3.0):
        return x.clamp(min=1e-6).pow(p).mean(dim=(2, 3)).pow(1 / p)

    out = []
    with torch.no_grad():
        for i in range(0, len(files), 16):
            batch = torch.stack([load(f) for f in files[i : i + 16]])
            started = time.perf_counter()
            f3 = body(batch)
            f4 = top(f3)
            both = torch.cat([torch.nn.functional.normalize(pooled(f3), dim=1), torch.nn.functional.normalize(pooled(f4), dim=1)], dim=1)
            out.append(torch.nn.functional.normalize(both, dim=1).numpy())
            if timings is not None:
                timings.append((time.perf_counter() - started) / len(batch))
            report(min(1.0, (i + 16) / max(1, len(files))), 'looking at every frame')
    result = np.concatenate(out) if out else np.zeros((0, 3072), dtype=np.float32)
    np.save(out_path, result)
    return result
