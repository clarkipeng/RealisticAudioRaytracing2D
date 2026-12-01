# Where the walk's time goes at 100,000 rays — 1 December 2026

**Neither remaining road step is supported: accumulation is about 0.2 ms of 12.45 ms and the walk's own traversal about 3.7 ms; the other ~6 ms is the rest of the walk.
No code changed: the diagnostics are the walk's existing profile flags (`PathProfileFlags`, MethodPath.hlsl), so there is no side branch.**

## Method

`TakeChecks.MeasurePathLiveBudget`, the Church speech walk, 100,000 rays (`population=100000,maximum=100000,iterationCap=16,edgeSlice=4,denoise=1`), 15 rounds of 8 updates, 120 updates per variant.
All six variants ran interleaved in one `--alone` job ([`run.sh`](run.sh), raw lines in [`results.txt`](results.txt)): 284 s, no overflow, one tree rebuild, about 82,700 rays in flight in each.
Median tracer time per update, with the 10th-90th percentile range.

| Variant (flag) | What it removes | Tracer | Difference from base |
|---|---|---:|---:|
| base | nothing | 12.45 ms [11.62-13.22] | |
| nodeposit (1) | every histogram deposit: the fixed-point atomics, the count atomic, the hashing and direction split | 12.26 ms [11.62-16.20] | -0.19 ms (-1.5%) |
| nolistener (4) | the listener connections (their traces and shading) | 12.20 ms [11.45-13.25] | -0.25 ms |
| noedge (8) | the edge connections | 10.55 ms [10.03-11.27] | -1.90 ms |
| noconn (13) | deposits, listener and edge connections | 10.17 ms [9.82-12.96] | -2.28 ms |
| twice (32768) | nothing: adds a second identical trace per walk segment | 16.13 ms [15.15-22.18] | +3.68 ms |

## What it implies

- Accumulation is not the bottleneck. Removing all of it, atomics included, saves at most 0.19 ms (1.5%, inside the percentile spread), so per-group atomics cannot give more than that and were not built.
- The walk's own scene traversal costs about 3.7 ms (a second trace of every segment adds that), 30% of the update. An 8-wide tree could at best shave part of that. Hardware ray queries already replace the traversal and gained nothing (rayquery-2026-12-01), which fits a traversal that is a modest share, not the limit.
- The edge connections cost 1.9 ms, the largest single removable piece; the listener connections only 0.25 ms.
- The remaining ~6 ms (12.45 minus about 3.7 of walk traversal and 2.3 of connections and deposits) is the walk's other work per event: material lookup and sampling, roulette and splitting, state updates, and divergence inside a group. This profile does not split it further.

## Next

Nothing was faster, so no change was kept and no test was added.
The next measurement splits that remaining ~6 ms with the same flags method (a variant that stops after the intersection, one with a constant material) before choosing a step.
Base here is 12.45 ms against 12.16-12.40 ms in the earlier notebooks, the same variant on the same machine.
