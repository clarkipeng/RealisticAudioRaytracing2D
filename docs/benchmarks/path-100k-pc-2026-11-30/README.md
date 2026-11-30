# 100,000 rays on the gaming PC — 30 November 2026

**Not counted: no run had the card to itself.**
Steam (Windows, `steam.exe`, a C+G process) was on the GPU in all 15 of 15 card samples, so by the rule for timed runs (nvidia-smi shows no other process) none of these numbers is a measurement.
Nothing else was on the card: the only other process in any sample was this run's own Unity.
They are reported below as what the runs printed, so a clean rerun has something to compare against.

## Setup

- PC: RTX 5070 Laptop (8 GB), Unity 6000.4.1f1 on D3D12, driven from WSL.
- Test: `TakeChecks.MeasurePathLiveBudget` (`Assets/Tests/Editor/PathGpuAudioChecks.cs`), the Church speech walk, one source and listener, 1,024-sample updates at 48 kHz (21.3 ms period).
- Each variant ran as its own `~/.agentworld/bin/gpu --alone` job; [`run.sh`](run.sh) is the exact script and [`card.sh`](card.sh) the sampler (WSL and Windows `nvidia-smi`, every 10 s and once at the end).
- Raw output and every card sample: [`results.txt`](results.txt).

## Results (PC, not counted)

Median per update, with the 10th–90th percentile range.

| Variant | Rays | Tracer | Audio | CPU calls | Updates |
|---|---:|---:|---:|---:|---:|
| c100: fixed 100,000 | 100,000 (82,715 in flight) | 12.47 ms [11.55–12.94] | 3.62 ms [2.86–31.63] | 0.72 ms | 120 |
| c23k: fixed 23,000 | 23,000 (18,989 in flight) | 4.24 ms [3.90–4.68] | 2.42 ms [2.08–3.04] | 0.33 ms | 120 |
| auto6: 6 ms budget | 11,816 [5,574–16,200] | 3.17 ms [2.70–3.90] | 2.51 ms [2.09–3.20] | 0.45 ms | 320 |

All variants: `iterationCap=16, edgeSlice=4, denoise=1`, no queue overflow, one trace-tree rebuild.

## Against the Mac

On the Mac (Apple M5, Metal) the same 100,000 rays took 14.66 ms of tracer and about 2 ms of audio per update ([handoff](../../handoff-gaming-pc.md)).
On the PC, with Steam sharing the card, the tracer took 12.47 ms: 100,000 rays fit inside the 21.3 ms period with about 5 ms to spare at the median.
The audio's 90th percentile of 31.63 ms at 100,000 rays is a tail that would miss the period; whether it comes from the tracer's load or from the shared card needs a clean run.
The 6 ms auto-budget settled near 12,000 rays (median), below the Mac's about 17,600; this run does not show why.

## What would make it count

A rerun of `run.sh` with Steam closed on the PC, with every card sample showing only Unity.
