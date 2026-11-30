# 100,000 rays on the gaming PC — 30 November 2026

**Not counted yet: no run had the card to itself.**
A run counts when, for its whole length, no process but its own Unity and idle clients (Steam) is on the card, and the card's utilisation before Unity starts (the baseline) stays near zero.
Windows `nvidia-smi pmon` gives no per-process `sm%` for Steam (it prints "-"), so the baseline of the whole card is Steam's measured share.
Both attempts so far ran as `--alone` jobs but shared the card with work the PC's queue did not yet count; the queue's fixes for that are being installed, and then `run.sh` reruns.
The numbers below are what the runs printed, kept so a clean rerun has something to compare against.

## Setup

- PC: RTX 5070 Laptop (8 GB), Unity 6000.4.1f1 on D3D12, driven from WSL.
- Test: `TakeChecks.MeasurePathLiveBudget` (`Assets/Tests/Editor/PathGpuAudioChecks.cs`), the Church speech walk, one source and listener, 1,024-sample updates at 48 kHz (21.3 ms period).
- Each variant runs as its own `~/.agentworld/bin/gpu --alone` job; [`run.sh`](run.sh) is the exact script and [`card.sh`](card.sh) the sampler (card utilisation, WSL CUDA processes, Windows processes with `pmon` `sm%`).
- Raw output and every card sample: [`results-1.txt`](results-1.txt) (first attempt), [`results-2.txt`](results-2.txt) (second).

## Results (PC, not counted)

Median per update, with the 10th–90th percentile range.

| Attempt | Variant | Rays | Tracer | Audio | CPU calls | Also on the card |
|---|---|---:|---:|---:|---:|---|
| 1 | c100: fixed 100,000 | 100,000 (82,715 in flight) | 12.47 ms [11.55–12.94] | 3.62 ms [2.86–31.63] | 0.72 ms | Steam only (5 of 5 samples); no baseline taken |
| 1 | c23k: fixed 23,000 | 23,000 (18,989 in flight) | 4.24 ms [3.90–4.68] | 2.42 ms [2.08–3.04] | 0.33 ms | Steam only (5 of 5); no baseline |
| 1 | auto6: 6 ms budget | 11,816 [5,574–16,200] | 3.17 ms [2.70–3.90] | 2.51 ms [2.09–3.20] | 0.45 ms | Steam only (5 of 5); no baseline |
| 2 | c100 | 100,000 (82,714 in flight) | 12.53 ms [11.40–16.22] | 3.12 ms [2.76–6.58] | 0.67 ms | another Unity at up to 22% `sm`; baseline card 0–39% |
| 2 | c23k | 23,000 (18,988 in flight) | 6.54 ms [5.52–7.64] | 3.67 ms [2.94–8.61] | 0.58 ms | another Unity and three WSL CUDA processes; baseline card 0–41% |

All variants: `iterationCap=16, edgeSlice=4, denoise=1`, no queue overflow, one trace-tree rebuild.
Attempt 2's auto6 never started (the machine restarted).
Attempt 1 only checked which processes were present; it did not measure the card's load, so its Steam-only runs can't be judged by the baseline rule.

## Against the Mac

On the Mac (Apple M5, Metal) the same 100,000 rays took 14.66 ms of tracer and about 2 ms of audio per update ([handoff](../../handoff-gaming-pc.md)).
On the PC both 100,000-ray runs printed about 12.5 ms of tracer, inside the 21.3 ms period with about 5 ms to spare at the median, but neither had the card alone.
The 23,000-ray tracer moved from 4.24 ms to 6.54 ms between attempts as the other load grew, so shared runs can't be compared to each other or to the Mac.
