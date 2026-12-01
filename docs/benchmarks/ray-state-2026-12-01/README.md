# Packing the path method's ray state — 1 December 2026

**Not attempted as code: the ray state's memory traffic is at most about 0.4 ms of the 12 ms tracer, so packing 160 bytes towards 64 cannot make 100,000 rays meaningfully faster.**
No packing was written; this notebook is the measurement that stops it.

## What the state is

`PathRay` (`Assets/Shaders/MethodPath.hlsl`) is 160 bytes: 10 float4 (position and path time, direction and age, 8 band fluxes, 8 band attenuations, the plane, four scalars, four meta words, the delay rate).
A ray is read once at the start of the walk, written once when it stops (`PathKeep`), then read by the sort's count pass, read and written (once per copy) by its scatter pass.
At 100,000 rays that is about 16 MB per pass, roughly 80 MB per update.
The walk's registers during an update do not depend on the stored layout: the walk unpacks the fields into the same locals (`Phi0[8]`, `C[8]`, the chain, the branch reservoir), so packing the stored state could not lower occupancy.

## Measurement

`TakeChecks.MeasurePathLiveBudget` with `stages=1` (a fence after each stage of the update), the Church speech walk, 100,000 rays (82,714 in flight), 120 updates, one `--alone` job ([`run.sh`](run.sh), `c100stages`); baseline card 0% in 10 of 10 samples, only idle Unity and Steam on the card.
Medians per update, each stage including one empty fence's round trip (0.09 ms):

| Stage | Median |
|---|---:|
| walk (traversal, scoring, the state's read and write) | 11.92 ms |
| sort (count, scan, scatter: reads and writes the whole pool) | 0.45 ms |
| clear, ends, ring, begin, edges, expand, upload, tail | 0.1-0.5 ms each |

The fences make the tracer 13.88 ms [12.86-14.70] here, against 12.16-12.40 ms unfenced in the [counted run](../path-100k-pc-2026-11-30/README.md) and the [ray query notebook](../rayquery-2026-12-01/README.md) (on branch `agentworld/audio-rayquery`).

The sort is the one stage that is almost nothing but state traffic: 0.45 ms, 0.36 ms net of the fence, for about 64 MB moved, 3% of the tracer.
Halving the state at best halves that and the state's share of the walk's start and end, about 0.3 ms of 12 ms in all (2.5%), which is inside the 10th-90th percentile spread (11.3-13.0 ms) of the unfenced runs; octahedral decoding, half-precision conversion and bitfields would add ALU to every ray of the walk in return.

## What follows

The walk, 86% of the tracer, is not limited by the state's memory.
Together with the ray queries' result (exact, no faster), the time is in the walk's own work per ray: divergence across a group, scoring and the roulette, and the global atomics (step 5 of the road, not yet profiled).
No variant was timed at 23,000 rays, and no test was added, since no code changed.
