# 100,000 rays on the gaming PC — 30 November 2026

**Counted: 100,000 rays take 12.40 ms of tracer per update on the PC, inside the 21.3 ms period.**
A run counts when, for its whole length, no process but its own Unity and idle clients (Steam) is on the card, and the card's utilisation before Unity starts (the baseline) stays near zero.
Attempt 3 ran after the gate's fixes (card memory measured per process, an unreadable card holding every card user), each variant as its own `--alone` job: in all three the baseline was 0% in 10 of 10 samples and the card read 0% in every later sample but the last, which is Unity's own work.
Caveat: another project's Unity (a batch PlayMode test, pid 34872) was resident on the card in every sample, 78 of 78, yet `pmon` showed no `sm%` for it and the card read 0%, so it was idle on the GPU; Steam was present too.
Attempts 1 and 2 are kept below because they did not count.

## Setup

- PC: RTX 5070 Laptop (8 GB), Unity 6000.4.1f1 on D3D12, driven from WSL.
- Test: `TakeChecks.MeasurePathLiveBudget` (`Assets/Tests/Editor/PathGpuAudioChecks.cs`), the Church speech walk, one source and listener, 1,024-sample updates at 48 kHz (21.3 ms period).
- Each variant runs as its own `~/.agentworld/bin/gpu --alone` job; [`run.sh`](run.sh) is the exact script and [`card.sh`](card.sh) the sampler (card utilisation, WSL CUDA processes, Windows processes with `pmon` `sm%`).
- Raw output and every card sample: [`results-1.txt`](results-1.txt) (first attempt), [`results-2.txt`](results-2.txt) (second), [`results-3.txt`](results-3.txt) (third, counted).

## Results (PC)

Median per update, with the 10th–90th percentile range.

| Attempt | Variant | Rays | Tracer | Audio | CPU calls | Also on the card |
|---|---|---:|---:|---:|---:|---|
| 1 | c100: fixed 100,000 | 100,000 (82,715 in flight) | 12.47 ms [11.55–12.94] | 3.62 ms [2.86–31.63] | 0.72 ms | Steam only (5 of 5 samples); no baseline taken |
| 1 | c23k: fixed 23,000 | 23,000 (18,989 in flight) | 4.24 ms [3.90–4.68] | 2.42 ms [2.08–3.04] | 0.33 ms | Steam only (5 of 5); no baseline |
| 1 | auto6: 6 ms budget | 11,816 [5,574–16,200] | 3.17 ms [2.70–3.90] | 2.51 ms [2.09–3.20] | 0.45 ms | Steam only (5 of 5); no baseline |
| 2 | c100 | 100,000 (82,714 in flight) | 12.53 ms [11.40–16.22] | 3.12 ms [2.76–6.58] | 0.67 ms | another Unity at up to 22% `sm`; baseline card 0–39% |
| 2 | c23k | 23,000 (18,988 in flight) | 6.54 ms [5.52–7.64] | 3.67 ms [2.94–8.61] | 0.58 ms | another Unity and three WSL CUDA processes; baseline card 0–41% |
| **3 (counted)** | c100 | 100,000 (82,715 in flight), 120 updates | **12.40 ms [11.31–13.02]** | 3.27 ms [2.80–4.43] | 0.76 ms | idle Unity and Steam; baseline 0% (10 of 10), card 0% in 47 of 48 samples |
| **3 (counted)** | c23k | 23,000 (18,989 in flight), 120 updates | 4.35 ms [4.02–4.77] | 2.91 ms [2.32–4.05] | 0.58 ms | same; baseline 0% (10 of 10), card 0% in 14 of 15 |
| **3 (counted)** | auto6 (6 ms budget) | 5,476 [4,976–7,461], 320 updates | 2.99 ms [2.64–3.52] | 2.81 ms [2.34–3.58] | 0.58 ms | same; baseline 0% (10 of 10), card 0% in 14 of 15 |

All variants: `iterationCap=16, edgeSlice=4, denoise=1`, no queue overflow, one trace-tree rebuild.
Attempt 2's auto6 never started (the machine restarted).
Attempt 3's c100 is 12.40 ms of tracer plus 3.27 ms of audio, 15.7 ms of the 21.3 ms period (5.6 ms to spare, medians).
Attempt 1 only checked which processes were present; it did not measure the card's load, so its Steam-only runs can't be judged by the baseline rule.

## Against the Mac

On the Mac (Apple M5, Metal) the same 100,000 rays took 14.66 ms of tracer and about 2 ms of audio per update ([handoff](../../handoff-gaming-pc.md)).
On the PC the counted run took 12.40 ms of tracer (11.31-13.02 over 120 updates) and 3.27 ms of audio: the tracer is 2.3 ms faster than the Mac's, the audio about 1 ms slower.
The 23,000-ray tracer is 4.35 ms now against 4.24 ms in attempt 1 (Steam only) and 6.54 ms in attempt 2 (shared), so the shared run was the outlier.
