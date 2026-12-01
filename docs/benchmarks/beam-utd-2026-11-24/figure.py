"""Ray method against the FDTD wave field around the half-plane and wedge: scattered energy per octave band along the arcs.

    python figure.py            # writes beam-utd-arcs.png and prints the error tables (README)
"""
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import compare as c
import wave_cases as wc

wave = json.load(open('wave.json'))
rays = {'before': c.read_rays('rays-before.txt'), 'beams only': c.read_rays('rays-beams.txt'), 'width at closest approach': c.read_rays('rays-lc.txt')}
BANDS = wc.BANDS
fig, axes = plt.subplots(4, 4, figsize=(17, 13), sharex=True)
for row, key in enumerate(('halfplane-A', 'wedge-A', 'halfplane-B', 'wedge-B')):
    phis, clear, w, *_ = c.scattered(wave, rays['before'], key)
    boundary = 180 - wc.SOURCE_ANGLES[key.split('-')[1]][0]
    for b, ax in enumerate(axes[row]):
        ax.semilogy(phis, w[:, b], 'k', lw=2, label='wave (FDTD)')
        for (name, r), style in zip(rays.items(), ('C0--', 'C2:', 'C3-')):
            ax.semilogy(phis, c.scattered(wave, r, key)[3][:, b], style, lw=1.3, label=name)
        ax.axvline(boundary, color='gray', lw=.8); ax.axvline(180, color='gray', lw=.8, ls=':')
        ax.axvline(180 + wc.SOURCE_ANGLES[key.split('-')[1]][0], color='gray', lw=.8)
        ax.set_ylim(1e-6, 1)
        if row == 0: ax.set_title(f'{BANDS[b]} Hz')
        if b == 0: ax.set_ylabel(f'{key}\nscattered energy')
        if row == 3: ax.set_xlabel('listener angle from the lit face (degrees)')
axes[0, 0].legend(fontsize=8)
fig.suptitle('Scattered energy (direct sound removed), ray method against the FDTD wave field. Grey lines: reflection boundary, the screen\'s plane, shadow boundary')
fig.tight_layout(); fig.savefig('beam-utd-arcs.png', dpi=80)

REGIONS = (('lit, 10 degrees or more inside the reflection boundary', lambda p, rb, cl: p < rb - 10),
           ('within 10 degrees of the reflection boundary', lambda p, rb, cl: abs(p - rb) <= 10),
           ('beyond the reflection boundary, line of sight clear', lambda p, rb, cl: (p >= rb + 10) & cl),
           ('shadow', lambda p, rb, cl: ~cl))
for label, r in rays.items():
    print(label)
    for name, sel in REGIONS:
        errs = []
        for key in wave['cases']:
            phis, clear, w, ry, _ = c.scattered(wave, r, key)
            m = sel(phis, 180 - wc.SOURCE_ANGLES[key.split('-')[1]][0], clear)
            errs.append(10 * np.log10(ry[m].sum(0) / w[m].sum(0)))
        print(f'| {name} | ' + ' | '.join(f'{x:+.2f}' for x in np.mean(errs, 0)) + ' |')
