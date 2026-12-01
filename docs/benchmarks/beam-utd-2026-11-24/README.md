# The beam kernel and UTD near reflection boundaries, against FDTD

What changed for the reader: nothing in the shader. Both candidate changes were measured against FDTD and neither is kept: the closest-approach beam width moves nothing a test can show, and the UTD lit-face term is not where the error is.
The UTD lit-face term is not changed, because the wave runs show that UTD is not where the error is.
The excess near and beyond a reflection boundary is the beams' Gaussian tail, and no change small enough to keep fixes it.

![Scattered energy, ray method against FDTD, on the four cases and four bands](beam-utd-arcs.png)

## The cases

`wave_cases.py` runs the FDTD solver (`tools/fdtd_wave.py`, now CuPy/CUDA, 12 s per case on the RTX 5070 laptop GPU) on a rigid half-plane (a one-cell screen) and a 90-degree solid quadrant (exterior wedge 270 degrees), edge along z.
Listeners sit on an arc of radius 2 m around the edge, every 5 degrees from 5 to 250 degrees measured from the lit face; the face is x = 0, y < 0, lit on its x < 0 side.
Source A is at 26.565 degrees and sqrt(5) m from the edge, B at 60 degrees and 2 m; the reflection boundary is at 153.4 (A) and 120 degrees (B), the shadow boundary at 206.6 and 240 degrees.
Grid spacing 0.02 m, pulse peak 2.4 kHz, 45 ms, PML on every face the solids touch; the band energy is the band's power filter over 60 Hz to 2.4 kHz in 20 Hz steps.
The direct sound is exact in the ray method, so both sides compare the scattered field: the wave's |H - V H_free|^2 (V = 1 where the line of sight is clear) against the ray method's band energy minus V / r^2.
The ray side is `TakeChecks.MeasureBeamUtdArc` (`ACOUSTIC_BEAM_UTD=1`; `beams` turns the edge terms off), 2^20 rays per listener, the default non-walk path.
`arc.sh` runs it, `compare.py` and `figure.py` compare it with `wave.json`.

## Error per band (10 log10 ray / wave, dB)

Over the lit side and the transition, angles up to 170 degrees, the four cases separately (a positive number is too much energy):

| Case | 125 Hz before | 250 | 500 | 1,000 | 125 Hz lc width | 250 | 500 | 1,000 |
|---|---|---|---|---|---|---|---|---|
| half-plane, A | +0.18 | +0.06 | +0.05 | +0.20 | +0.11 | -0.01 | -0.01 | +0.17 |
| wedge, A | +0.34 | +0.24 | +0.23 | +0.38 | +0.28 | +0.17 | +0.17 | +0.34 |
| half-plane, B | -0.24 | -0.01 | -0.06 | -0.01 | -0.29 | -0.07 | -0.11 | -0.03 |
| wedge, B | -0.12 | +0.11 | +0.05 | +0.11 | -0.17 | +0.04 | +0.01 | +0.08 |

The mean absolute error over these 16 values falls from 0.149 to 0.129 dB.
By region of the arc (mean of the four cases):

| Region | before: 125 / 250 / 500 / 1,000 | lc width: 125 / 250 / 500 / 1,000 | beams only |
|---|---|---|---|
| lit, 10 degrees or more inside the boundary | -0.17 / -0.07 / -0.07 / +0.06 | -0.23 / -0.13 / -0.11 / +0.03 | -0.33 / -0.19 / -0.16 / -0.01 |
| within 10 degrees of the boundary | +5.28 / +4.48 / +3.66 / +2.97 | +5.17 / +4.38 / +3.60 / +2.94 | +5.01 / +4.27 / +3.49 / +2.82 |
| beyond the boundary, line of sight clear | +5.33 / +3.67 / +1.86 / +0.49 | +5.10 / +3.45 / +1.74 / +0.43 | +4.11 / +2.18 / -0.46 / -3.55 |
| shadow | +0.00 / +0.21 / +0.28 / +0.40 | +0.00 / +0.21 / +0.28 / +0.40 | (no diffraction) |

## What the wave runs say

- **Normalisation (change not kept).**
  Taking the width at the ray's closest approach L instead of the image's distance (the "lc width" columns) integrates the kernel to 1 where the old width integrates to 1.036 at 125 Hz, and it moves 11 of the 16 values toward the wave (0.149 to 0.129 dB), but by 0.03 to 0.07 dB, inside the FDTD's own accuracy.
  A single specular reflection off a large mirror (125 Hz, 2^20 rays) reads 1.014, 1.024 and 1.035 times the image-source energy for source-listener distances of 5.5, 1.4 and 0.36 m with the closest-approach width, and 1.016, 1.025 and 1.035 with the old one: the two widths differ by 0.1 to 0.2%, not 3.6%.
  So no measurement moves with the width, no test can fail on it, and the shader keeps the old line.
  Unsettled: the offset the mirror reads (+1.4 to +3.5%, growing as the beam widens against the path) is not the width; its cause is not found.
- **The error is the beams'.**
  With the edge terms off the arcs are within 1 dB of the full method up to the plane of the screen, 180 degrees; UTD's terms only matter behind the screen, where the full method reads within 0.4 dB of the wave and the beams read nothing.
  So the 25 to 30% (1.3 dB) deficit on the lit side and the excess beyond the boundary are properties of the beam kernel, not of UTD's lit-face term.
- **Why an energy sum cannot match here.**
  At the reflection boundary the wave field is half the reflected amplitude, a quarter of its energy; the beams' smoothing of an energy step leaves a half, which is the +3 to +5 dB within 10 degrees of the boundary.
  Beyond the boundary the wave's energy falls as the diffracted field's tail while the beams' Gaussian tail dominates it, by 5 dB at 125 Hz and falling to 0.4 dB at 1 kHz.
  Inside the boundary the wave has Fresnel's first lobe (a rise of 1 to 1.4 dB above the reflected energy a few tens of degrees in), the interference of the reflected and diffracted fields, which an incoherent sum has no term for.
- **UTD's reflection-boundary weight (B.1 of the earlier notebook) changes nothing in these cases.**
  The face the weight would wrongly apply to is not lit by either source, and its transition argument is large there, so the weight is 1 anyway.

## Not settled

- A one-sided kernel (no beam deposit beyond the geometric reflection boundary, where UTD carries the field) or an amplitude-consistent one (the smoothing applied to the reflected amplitude, then squared, which gives a quarter at the boundary) would address the dominant error.
  Neither is built: both need each beam's signed distance to the reflecting face's boundary, which the walk does not have today.
- The lit-side deficit needs a coherent cross term between the reflected beam and UTD's reflection-boundary term; band-averaged it is not zero inside the first Fresnel zone.
- The runs cover rigid, frequency-independent faces at 2 m; the 2 kHz band and the persistent and walk-diffraction variants were not rerun.
