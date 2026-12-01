"""FDTD ground truth for the beam kernel and the UTD lit-face term.

A half-plane (one-cell screen) and a 90-degree solid quadrant (exterior wedge 270 degrees), both with the edge
along z through the origin, a point source above the lit face and arcs of listeners of radius R around the edge.
The solids are larger than the domain, so they run through the PML on every side they touch and are infinite there.
The direct sound is exact in both methods, so only the scattered field (reflected plus diffracted) is compared:
|H_case - V H_free|^2 with V = 1 where the line of sight is clear, weighted by the octave band's power filter.

Run through the lab's GPU gate:  gpu --vram 2G --ram 4G python wave_cases.py
"""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'tools'))
import fdtd_wave as fw          # noqa: E402
import method_compare as mc     # noqa: E402

BANDS = (125, 250, 500, 1000)
RADIUS = 2.0
SPACING = 0.02
PEAK_HZ = 2400.0
DURATION = 0.045
SOURCE_ANGLES = {'A': (26.565, math.sqrt(5)), 'B': (60.0, 2.0)}   # source angle from the lit face (degrees), distance from the edge
GEOMETRIES = ('halfplane', 'wedge')


def angles():
    """Listener angles phi in degrees from the lit face, around the edge (the Unity frame of KnifeEdgeFixture)."""
    return np.arange(5, 251, 5.0)


def around(phi, radius):
    """The point at angle phi from the lit face, the face being x = 0, y < 0, lit on its x < 0 side."""
    p = math.radians(phi)
    return (-radius * math.sin(p), -radius * math.cos(p), 0.0)


def listener(phi):
    return around(phi, RADIUS)


SOURCES = {name: around(phi, d) for name, (phi, d) in SOURCE_ANGLES.items()}


def blocked(source, point):
    """Does the segment cross the plane x = 0 at y < 0, where the screen is?"""
    (sx, sy, _), (px, py, _) = source, point
    if sx * px >= 0:
        return False
    return sy + (py - sy) * sx / (sx - px) < 0


def walls(kind):
    if kind == 'halfplane':
        return [dict(center=(-SPACING / 2, -10.0, 0.0), half=(SPACING / 2, 10.0, 10.0))]
    return [dict(center=(10.0, -10.0, 0.0), half=(10.0, 10.0, 10.0))]


def run(kind, source, hz, free):
    points = np.array([listener(p) for p in angles()])
    scene = dict(source=source, points=points.ravel().tolist(), walls=walls(kind))
    low, high = fw.scene_bounds(scene, 0.5, free_field=True)
    grid = fw.make_grid(low, high, SPACING, 16)
    solid = np.zeros(grid.shape, np.uint8) if free else fw.voxelize(grid, scene['walls'])[0]
    out = fw.Simulation(grid, solid).run(source, points, DURATION, PEAK_HZ, work_fraction=1.0)
    return fw.transfer(out['pressure'], out['source'], out['dt'], hz).T, out['timing']   # [listeners, frequencies]


def main():
    hz = np.arange(60.0, 2400.0 + 1, 20.0)
    result = dict(radius=RADIUS, spacing=SPACING, bands=list(BANDS), angles=angles().tolist(), cases={})
    for name, source in SOURCES.items():
        free, _ = run('halfplane', source, hz, True)
        direct = mc.levels_from_complex(free, hz, BANDS)
        clear = np.array([not blocked(source, listener(p)) for p in angles()])
        for kind in GEOMETRIES:
            H, timing = run(kind, source, hz, False)
            scattered = mc.levels_from_complex(H - free * clear[:, None], hz, BANDS)
            result['cases'][f'{kind}-{name}'] = dict(
                source=list(source), clear=clear.tolist(), direct=direct.tolist(), scattered=scattered.tolist(),
                total=mc.levels_from_complex(H, hz, BANDS).tolist(), timing=timing)
            print(kind, name, 'done', timing['wallSeconds'], flush=True)
    json.dump(result, open(os.path.join(HERE, 'wave.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
