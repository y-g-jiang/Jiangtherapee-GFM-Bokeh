"""One light on a plane. Run in the pinned ML-Bokeh environment with Lens Bench.

Give JGB the actual central view of the same splats that ML-Bokeh integrates.
Fix the object distance to isolate aperture transport from depth estimation.
"""
import argparse
import base64
import hashlib
import json
import math
from pathlib import Path
from unittest.mock import patch

import numpy as np

from bokeh.apo import bundle, psfs, rays, table
from bokeh.files import encode
from bokeh.lights import rear_sheet
from bokeh.matching import phone
from bokeh.optics import Settings
from bokeh.render import _weight
from bokeh.transport import Transport
from research.compare_mlbokeh import RENDERER, SAMPLES


WH = (2688, 2016)
FOCUS_M = .8
EQ = 35.
FX = EQ * math.hypot(*WH) / math.hypot(36, 24)
SIZE = 161
HALF = SIZE // 2
CROP = 81
DISPLAY_GAIN = 4.  # Same +2 EV for both renderers and the reference, never for scoring.
ANGLE = math.atan2(WH[1], WH[0])
# Ideal pupil control, two amounts of defocus, then change only the field.
CASES = [('disc', 8., 0.), ('35AA', 1.6, 0.), ('35AA', 8., 0.), ('35AA', 8., .85)]


class LocalPupil(Transport):
    """One render tile at a known field position in the full sensor."""
    def __init__(self, settings, lens, field):
        super().__init__(settings, WH)
        self.ideal = lens == 'disc'
        self.field = field

    def coords(self, x, y):
        return self.field, ANGLE

    def forward(self, q, field, theta):
        if self.ideal:
            kernel = phone(abs(self.pair(q)[1]), 0., 0., count=131072)
            return np.stack([kernel] * 3)
        return super().forward(q, field, theta)


def observed_plane(z, radius, field):
    """Flat, luminous disc in the observed plane. No sharp source in either input."""
    import torch
    from sharp.utils.gaussians import Gaussians3D

    # A dense grid of identical splats describes the finite phone footprint.
    # Positions are in full-frame coordinates, including the off-axis case.
    y, x = np.mgrid[-32:33, -32:33] * .375
    if radius >= x.max():
        raise ValueError('Insufficient sampling domain')
    keep = np.hypot(x, y) <= radius
    offset = np.array(WH) * (.5 * field)
    xy = np.stack([x[keep], y[keep]], 1) + offset
    xyz = np.column_stack([xy * (z / FX), np.full(len(xy), z)])

    def tensor(values):
        return torch.as_tensor(values, dtype=torch.float32, device='cuda')

    def repeat(values):
        return tensor(np.tile(values, (1, len(xy), 1)))

    cloud = Gaussians3D(
        mean_vectors=tensor(xyz[None]),
        singular_values=repeat([.46, .46, .01]) * (z / FX),
        quaternions=repeat([1., 0., 0., 0.]),
        colors=repeat([.96] * 3),
        opacities=repeat([.30])[..., 0].contiguous(),
    )
    intr = np.eye(4)
    intr[0, 0] = intr[1, 1] = FX
    intr[:2, 2] = SIZE / 2 - offset
    return cloud, tensor(intr)


def views(z, field, src, pupil_m):
    """Return the canonical observation and the upstream linear aperture average."""
    import torch
    from sharp.utils import bokeh_renderer, color_space
    from sharp.utils.gaussians import SceneMetaData
    from sharp.utils.gsplat import GSplatRenderer

    code = Path(bokeh_renderer.__file__).read_bytes().replace(b'\r\n', b'\n')
    if hashlib.sha256(code.replace(b'\n', b'\r\n')).hexdigest() != RENDERER:
        raise ValueError('Unexpected ML-Bokeh version')
    renderer = GSplatRenderer(color_space='linearRGB')
    cloud, intr = observed_plane(z, src, field)
    meta = SceneMetaData(FX, (SIZE, SIZE), 'linearRGB')
    linear = []
    convert = color_space.linearRGB2sRGB

    def observe(image):
        linear.append(image.permute(1, 2, 0).cpu().numpy().copy())
        return convert(image)

    with torch.no_grad():
        center = renderer(cloud, torch.eye(4, device='cuda')[None], intr[None], SIZE, SIZE)
        source = center.color[0].permute(1, 2, 0).contiguous().cpu().numpy()
        with patch.object(color_space, 'linearRGB2sRGB', observe):
            frame = bokeh_renderer._accumulate_frame(
                cloud, renderer, intr, meta, pupil_m, SAMPLES, FOCUS_M)
        result, = linear
        encoded = convert(torch.from_numpy(result).cuda()).clamp(0, 1)
        np.testing.assert_array_equal(frame, (encoded * 255).byte().cpu().numpy())
    return source, result


def reference(bank, q):
    """Ray trace a delta, never the phone observation. Integrate at higher density."""
    if bank.ideal:
        # Integrate disc/pixel intersection using 64 by 64 subpixel samples.
        r = abs(bank.pair(q)[1])
        n = math.ceil(r + 1)
        u = np.arange(-n, n + 1)[:, None] + (np.arange(64) + .5) / 64 - .5
        a = np.square(u).ravel()
        area = (a[:, None] + a <= r*r).reshape(2*n+1, 64, 2*n+1, 64).mean((1, 3))
        kernel = np.stack([area / area.sum()] * 3)
    else:
        tab, info = table(1 / FOCUS_M, 2., 80, 96, 32)
        assert not info['extrapolated']
        data = rays(bundle(tab, bank.field, 262144), q, bank.pitch, ANGLE)
        n = math.ceil(np.max(np.abs(data[:2]))) + 1
        kernel = psfs(data, n)
    return np.pad(kernel.transpose(1, 2, 0), [(HALF-n, HALF-n)] * 2 + [(0, 0)])


def mass(image):
    return image.sum((0, 1), dtype=np.float64)


def disc_theory(a, b):
    """Leakage from a unit disc shifted by a uniform offset of radius a/b."""
    from scipy.integrate import quad
    from scipy.special import j1, jn_zeros

    if not 0 < a < b:
        raise ValueError('Expected increasing blur radii')
    ratio = a / b

    def integrand(t):
        overlap = 2 * math.acos(t/2) - t * math.sqrt(4-t*t) / 2
        return (1 - overlap / math.pi) * 2 * t / ratio**2

    leakage, _ = quad(integrand, 0., ratio)
    u = jn_zeros(1, 1)[0] / ratio
    return dict(tv=leakage, inner_px=b-a, outer_px=b+a,
                target_at_source_zero=float(2*j1(u)/u))


def run_case(lens, z, field):
    s = Settings(equiv=EQ, focal=8.71, fnumber=1.7, aperture=2., vignette=0.,
                 source_focus=1/FOCUS_M, focus=1/FOCUS_M, confidence=.75)
    bank = LocalPupil(s, lens, field)
    q = 1 / z
    src, dst = bank.pair(q)
    assert 0 < src < dst
    pupil = dst / ((s.focus - q) * FX)
    obs, ml = views(z, field, src, pupil)
    depth = np.full((SIZE, SIZE), q, 'f')
    jgb = rear_sheet(obs, depth, bank, lambda _: None, [(q, None)], _weight)
    target = reference(bank, q) * mass(obs)
    images = dict(input=obs, jgb=jgb, ml=ml, reference=target)
    metrics, tiles = {}, {}
    for key, image in images.items():
        if not np.isfinite(image).all() or image.min() < -1.e-5:
            raise ValueError('Invalid light transport')
        energy = mass(image)
        l1 = np.abs(image / energy - target / mass(target)).sum((0, 1))
        metrics[key] = dict(tv=float(l1.mean() * .5), flux=float((energy/mass(obs)).mean()))
        c = (SIZE - CROP) // 2
        crop = image[c:-c, c:-c]
        if np.max(abs(mass(crop) / energy - 1)) > .0001:
            raise ValueError('Insufficient crop')
        gain = 1. if key == 'input' else DISPLAY_GAIN
        if image.max() * gain > 1.:
            raise ValueError('Clipped example')
        tiles[key] = base64.b64encode(encode(crop * gain).tobytes()).decode('ascii')
    return dict(lens=lens, distance=z, field=field, source_px=src, target_px=dst,
                pupil_m=pupil, metrics=metrics, tiles=tiles)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    folder = parser.parse_args().output
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for case in CASES:
        row = run_case(*case)
        rows.append(row)
        print(case, row['metrics'], flush=True)
    control = rows[0]
    theory = disc_theory(control['source_px'], control['target_px'])
    info = dict(size=CROP, samples=SAMPLES, focus_m=FOCUS_M,
                display_gain=DISPLAY_GAIN, renderer_sha256=RENDERER,
                continuous_disc=theory, rows=rows)
    (folder / 'tiles.json').write_text(json.dumps(info), encoding='utf8')
    for row in rows:
        del row['tiles']
    (folder / 'metrics.json').write_text(json.dumps(info, indent=2)+'\n', encoding='utf8')


if __name__ == '__main__':
    main()
