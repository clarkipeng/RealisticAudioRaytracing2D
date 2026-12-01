# Hardware ray queries for the path tracer — 1 December 2026

**Not kept: inline ray queries trace the Church exactly but no faster (12.34 ms against 12.16 ms at 100,000 rays), so the software tree stays.**

## What was tried

The path method's GPU tracer walks its own BVH in the compute shader.
The experiment replaced that walk with DXR 1.1 inline ray queries (`RayQuery`, `#pragma require inlineraytracing`) for scene queries.
Unity 6000.4.1f1 on D3D12 supports it (`SystemInfo.supportsInlineRayTracing` is true on the RTX 5070).
The scene was one world-space mesh of the merged static tree's triangles, in the tree's own order, so the shader read the primitive id and normal from the tree's triangle nodes as before.
The code is on branch `agentworld/audio-rayquery-experiment` (commit 69d757e), not on main: kernels `TracePath3DRayQuery*`, `RayQueryScene.cs`, the setting `useRayQuery`, and the exactness test.

## Exactness (held)

`TakeChecks.RayQueryHitsMatchTheSoftwareTreeInTheChurch`: the Church (72 objects, 17,345 triangles), the same rays through both traversals.

| Batch | Rays | Hits | Hit on another triangle | Different | Worst relative distance difference |
|---|---:|---:|---:|---:|---:|
| fresh rays from points near random triangles (a quarter any-hit) | 262,144 | 213,278 | 0 | 0 | 0 |
| bounce rays from the software hit points | 262,144 | 216,357 | 0 | 0 | 0 |

## Speed (not faster)

`TakeChecks.MeasurePathLiveBudget`, the Church speech walk, 15 rounds of 8 updates, each variant its own `--alone` job under [`run.sh`](run.sh) (card sampler from [path-100k-pc-2026-11-30](../path-100k-pc-2026-11-30)).
Median per update with the 10th–90th percentile range, 120 updates each.
In all four jobs the baseline card utilisation was 0% in 10 of 10 samples and only idle Unity and Steam were on the card.

| Variant | Rays | Tracer | Audio |
|---|---:|---:|---:|
| c100, software tree | 100,000 (82,715 in flight) | 12.16 ms [11.25–12.61] | 2.57 ms |
| c100rq, ray query | 100,000 (82,714 in flight) | 12.34 ms [11.33–12.90] | 2.90 ms |
| c23k, software tree | 23,000 (18,989 in flight) | 4.18 ms [3.92–4.60] | 2.51 ms |
| c23krq, ray query | 23,000 (18,989 in flight) | 4.32 ms [4.01–4.74] | 2.72 ms |

The ray query timings are an upper bound on what it could do: the walk moves two objects (44 of 17,345 triangles), and the timed runs left them out of the hardware scene (the shipped check would have fallen back to the software tree), and no acceleration-structure update was counted.
Even so the ray query is 1.5% (100,000 rays) and 3.3% (23,000 rays) slower, inside the spread of the percentile ranges.

## Why it stops here

The measurement does not show the tracer to be bound by the BVH walk the hardware replaces; why was not investigated.
The work profile (README part 46) is the tool for finding where the time goes.
Per-instance transforms for the moved objects were not built, since the static part alone showed no gain.

The first jobs of this run (c100 and c23k software) are the same variants as the counted run of the 100,000-ray notebook and reproduce it (12.16 ms against 12.40 ms; 4.18 ms against 4.35 ms).
`run.sh` reproduces the table on the experiment branch (it needs the `rayQuery` variant key there).
