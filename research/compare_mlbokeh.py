"""Paired optical benchmark. Run prepare and ml in their own SHARP environments.

The environments exchange linear float32 splats. No second prediction, hidden
ground truth depth map, source WB, per-method tone mapping or PLY colour roundtrip.
The archive supplies the same single focus-distance measurement to both sides.
"""
import argparse
from contextlib import nullcontext
import hashlib
import json
import math
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from research.report import TITLES


RENDERER = '89306c82422b5cfcadf5e827a6e535fafd5b5000fa3f768df63015410fb8781b'
EQUIV = 35.047619
SAMPLES = 512


def read(folder, name):
    buf = cv2.imread(str(folder / (name + '.png')), cv2.IMREAD_COLOR)
    if buf is None:
        raise FileNotFoundError(folder / (name + '.png'))
    return np.ascontiguousarray(buf[..., ::-1])


def save(folder, name, image):
    if image.dtype != np.uint8 or not cv2.imwrite(str(folder / (name + '.png')), image[..., ::-1]):
        raise IOError(name)


def digest(image):
    return hashlib.sha256(image.tobytes()).hexdigest()


def prepare(source, folder):
    import torch
    from bokeh import sharp_scene
    from bokeh.files import decode, encode
    from bokeh.render import render, Settings
    from bokeh.scene import build
    from bokeh.transport import Transport

    config = json.loads((source / 'scene.json').read_text(encoding='utf8'))
    image = read(source, 'input')
    if digest(image) != config['sha']:
        raise ValueError(f'Unexpected source image in {source.name}')
    h, w = image.shape[:2]
    fx = EQUIV * math.hypot(w, h) / math.hypot(36, 24)
    net, device = sharp_scene.model()
    captured = []
    handle = net.register_forward_hook(lambda model, args, result: captured.append(result))
    try:
        table = sharp_scene.predict(image, EQUIV)
    finally:
        handle.remove()
    scene = build(table, image, EQUIV, anchor=tuple(config['anchor']))
    z = float(config['z'])
    scale = z * scene.focus
    if not (math.isfinite(scale) and scale > 0):
        raise ValueError('Invalid anchor distance')
    # Same global metric scale on XYZ and ellipsoid axes. Scaling neither
    # changes their centre projections nor their screen-space covariance.
    scene.layers[..., 3] /= scale
    scene.split /= scale
    with torch.inference_mode():
        from sharp.utils.gaussians import unproject_gaussians
        intr = torch.eye(4, device=device)
        intr[0, 0] = intr[1, 1] = fx
        intr[0, 2], intr[1, 2] = w / 2, h / 2
        intr[0] *= 1536 / w
        intr[1] *= 1536 / h
        cloud = unproject_gaussians(captured.pop(), torch.eye(4, device=device), intr, (1536, 1536))
        data = {key: x.detach().cpu().numpy() for key, x in cloud._asdict().items()}
        for key in ('mean_vectors', 'singular_values'):
            data[key] *= scale
        np.savez(folder / 'cloud.npz', **data)
    opt = Settings(equiv=EQUIV, focal=8.71, fnumber=1.67, source_focus=1/z, focus=1/z, register=False)
    bank = Transport(opt, (w, h), preview=False)
    radius = abs(bank.pair(1.)[1] - bank.pair(0.)[1]) / fx
    result, stats = render(decode(image), scene, opt, 0)
    if result.shape != image.shape or not np.isfinite(result).all():
        raise ValueError('Invalid optical output')
    save(folder, 'gfm', encode(result))
    info = dict(source=config['sha'], truth=digest(read(source, 'truth')), anchor=config['anchor'],
                z=z, scale=scale, width=w, height=h, fx=fx, radius=radius, device=stats.backend)
    (folder / 'calibration.json').write_text(json.dumps(info, indent=2), encoding='utf8')


def ml(folder, centered=False):
    import torch
    from sharp.utils import bokeh_renderer, color_space
    from sharp.utils.gaussians import Gaussians3D, SceneMetaData
    from sharp.utils.gsplat import GSplatRenderer

    # The reference checkout used CRLF. Accept identical source with LF.
    code = Path(bokeh_renderer.__file__).read_bytes().replace(b'\r\n', b'\n')
    if hashlib.sha256(code.replace(b'\n', b'\r\n')).hexdigest() != RENDERER:
        raise ValueError('Use the benchmark version of the ML-Bokeh renderer')
    d = json.loads((folder / 'calibration.json').read_text(encoding='utf8'))
    w, h, f = d['width'], d['height'], d['fx']
    with np.load(folder / 'cloud.npz', allow_pickle=False) as data:
        cloud = Gaussians3D(**{key: torch.from_numpy(data[key]).cuda() for key in data.files})
    renderer = GSplatRenderer(color_space='linearRGB')
    meta = SceneMetaData(f, (w, h), 'linearRGB')
    intr = torch.tensor([[f, 0, (w-1)/2, 0], [0, f, (h-1)/2, 0],
                         [0, 0, 1, 0], [0, 0, 0, 1]], device='cuda', dtype=torch.float32)
    if centered:
        # Sensitivity control. Move the renderer principal point to the
        # unprojection centre without changing focus or any Gaussian.
        intr[:2, 2] += .5
        trials = [('centered', d['radius'])]
    else:
        trials = [('nominal', .00875), ('matched', d['radius'])]
    # Keep the renderer's own truncated output. Also evaluate its exact
    # final linear image through GFM's round-to-nearest encoder. Observe
    # only the final conversion, without changing the returned tensor.
    convert = color_space.linearRGB2sRGB
    observed = []

    def final_conversion(linear):
        frame = convert(linear)
        if linear.shape == (3, h, w):
            observed.append((linear, frame))
        return frame

    hook = patch.object(color_space, 'linearRGB2sRGB', final_conversion) if centered else nullcontext()
    with torch.no_grad(), hook:
        for name, radius in trials:
            frame = bokeh_renderer._accumulate_frame(cloud, renderer, intr, meta, radius, SAMPLES, d['z'])
            if centered:
                from bokeh.files import encode
                (linear, converted), = observed
                expected = (converted.permute(1, 2, 0).clamp(0, 1) * 255).byte().cpu().numpy()
                np.testing.assert_array_equal(expected, frame)
                save(folder, 'rounded', encode(linear.permute(1, 2, 0).cpu().numpy()))
            save(folder, name, frame)


def score(source, folder):
    from bokeh.files import decode
    report = json.loads((folder / 'calibration.json').read_text(encoding='utf8'))
    target = read(source, 'truth')
    src = read(source, 'input')
    if digest(target) != report['truth'] or digest(src) != report['source']:
        raise ValueError('Archive changed during rendering')
    ref = decode(target)
    for key in ('input', 'nominal', 'matched', 'centered', 'rounded', 'gfm'):
        image = src if key == 'input' else read(folder, key)
        if image.shape != target.shape:
            raise ValueError('Mismatched frame dimensions')
        mse = np.mean(np.square(decode(image) - ref), dtype=np.float64)
        mae = np.mean(abs(image.astype('f') - target), dtype=np.float64)
        report[key] = dict(linear_psnr=-10 * math.log10(mse), srgb_mae=float(mae))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['prepare', 'ml', 'centered', 'score'])
    parser.add_argument('archive', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    report = {}
    cv2.setNumThreads(4)
    for name in TITLES:
        source = args.archive / name
        folder = args.output / name
        folder.mkdir(exist_ok=True, parents=True)
        if args.stage == 'prepare':
            prepare(source, folder)
        elif args.stage in ('ml', 'centered'):
            ml(folder, centered=args.stage == 'centered')
        else:
            report[name] = score(source, folder)
        print(args.stage, name, flush=True)
    if report:
        result = dict(renderer_sha256=RENDERER, samples=SAMPLES, scenes=report)
        (args.output / 'benchmark.json').write_text(json.dumps(result, indent=2)+'\n', encoding='utf8')


if __name__ == '__main__':
    main()
