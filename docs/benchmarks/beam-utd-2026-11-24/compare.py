"""Ray method against the wave ground truth on the half-plane and wedge arcs.

    python compare.py wave.json rays-before.txt [rays-after.txt] [--figure out.png]

A ray file holds the lines "arc <kind> <source> <phi> <E125> <E250> <E500> <E1000>" that
`TakeChecks.MeasureBeamUtdArc` writes (direct sound included, in units where free field is 1 / r^2).
The ray method's direct sound is exact, so its scattered energy is E - V / r^2 (V = 1 where the line of sight
is clear), against the wave's |H - V H_free|^2 (wave_cases.py).
The error is 10 log10(ray / wave) in dB, as the energy-weighted mean over each region of the arc
(lit side: the listener sees the image, the reflection boundary: within 10 degrees of it, shadow: no line of sight).
"""
import json
import math
import sys

import numpy as np

import wave_cases as wc


def read_rays(path):
    rays = {}
    for line in open(path):
        parts = line.split()
        if len(parts) == 8 and parts[0] == 'arc':
            rays.setdefault(f'{parts[1]}-{parts[2]}', {})[float(parts[3])] = [float(x) for x in parts[4:]]
    return rays


def scattered(wave, rays, key):
    case = wave['cases'][key]
    phis = wave['angles']
    clear = np.array(case['clear'], float)
    r2 = np.array([wc.RADIUS ** 2] * len(phis))
    # the listener's distance to the source: the direct sound's energy is 1 / d^2
    s = np.array(case['source'])
    d2 = np.array([sum((a - b) ** 2 for a, b in zip(wc.listener(p), s)) for p in phis])
    ray = np.array([rays[key][p] for p in phis]) - clear[:, None] / d2[:, None]
    return np.array(phis), clear > 0, np.array(case['scattered']), np.maximum(ray, 1e-12), d2


def regions(key, phis, clear):
    """Boundaries of one case: the reflection boundary (the mirror image's edge) and the shadow boundary."""
    name = key.split('-')[1]
    src = wc.SOURCE_ANGLES[name][0]
    reflection = 180 - src     # listener angle from the lit face where the reflected ray grazes the edge's plane
    return reflection


def report(wave, rays, label):
    rows = {}
    for key in wave['cases']:
        phis, clear, w, r, d2 = scattered(wave, rays, key)
        reflection = regions(key, phis, clear)
        lit = (phis < reflection - 10)
        edge = np.abs(phis - reflection) <= 10
        far = (phis >= reflection + 10) & clear
        shadow = ~clear
        for name, mask in (('lit', lit), ('reflection boundary', edge), ('beyond boundary', far), ('shadow', shadow)):
            if mask.any():
                rows[(key, name)] = 10 * np.log10(r[mask].sum(0) / w[mask].sum(0))
    return rows


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    wave = json.load(open(args[0]))
    for path in args[1:]:
        rows = report(wave, read_rays(path), path)
        print(path)
        for (key, region), db in rows.items():
            print(f'  {key:12s} {region:20s}', ' '.join(f'{x:+6.2f}' for x in db))


if __name__ == '__main__':
    main()
