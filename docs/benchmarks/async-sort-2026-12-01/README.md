# Async compute and sorting every fourth update — 1 December 2026

**Neither is kept: the audio synthesis on the background compute queue is about 25 times slower (404 ms against 15.82 ms per update), and sorting every second or fourth update is slower (22.77 and 19.40 ms against 15.82 ms).**
The code is on branch `agentworld/audio-async-code` (5 files, 98 lines added, 8 removed); this notebook is the only change here.

## What was tried

- **Async compute (`async=1`).**
  The synthesis commands run on `ComputeQueueType.Background`, after a gate that waits for the tracer's fence, and the readback waits for a fence behind them.
  `pipeline=1` additionally submits update N+1's trace before update N's readback, so the trace overlaps the synthesis and the CPU's wait.
  The data hazard is real: the next trace clears the buffer the synthesis reads, so exactness would need double buffering; none was written, since the upper bound below is already a loss.
- **Sort cadence (`sortEvery=2` and `4`).**
  Population control keys the sort on direction and cell every second or fourth update and keeps the rays' order in between (the key is the ray's place in the pool), a stable compaction with no extra kernel.
  The test `SortingEveryFourthUpdateKeepsTheResponseExactly` (same response as sorting every update) was written and not run: both variants are slower, so exactness cannot save it.

## Measurement

The Church speech walk, 100,000 rays (82,714 in flight), `TakeChecks.MeasurePathLiveBudget`, one variant per `--alone` job ([`run.sh`](run.sh)), 120 updates each (116 wall intervals).
`s` is that branch's default path (sort every update, synchronous), the same walk as the [counted run](../path-100k-pc-2026-11-30/README.md) (12.40 ms tracer there).
Medians [10th-90th percentile]:

| Variant | Wall per update (116) | Tracer (120) | Audio (120) |
|---|---:|---:|---:|
| `s` serial, sort every update | 15.82 [14.89-19.46] ms | 12.41 [11.41-12.92] ms | 3.05 [2.66-6.51] ms |
| `sa` serial, synthesis on the async queue | 404.02 [257.86-617.16] ms | 89.97 [60.53-132.87] ms | 310.65 [196.87-476.65] ms |
| `p` pipelined, one queue | 15.14 [13.93-17.73] ms | not recorded | not recorded |
| `pa` pipelined, async queue | 520.95 [279.92-778.84] ms | not recorded | not recorded |
| `s2` sort every second update | 22.77 [18.58-27.89] ms | 18.77 [14.85-22.08] ms | 3.14 [2.75-6.75] ms |
| `s4` sort every fourth update | 19.40 [16.78-30.94] ms | 14.61 [12.52-16.23] ms | 3.71 [3.22-18.54] ms |

- The async queue costs 25-35 times: in `sa` the CPU calls grow from 0.64 to 274 ms and the tracer, which still runs on the main queue, from 12.4 to 90 ms, so the main queue and the CPU wait on the gate and done fences; whether that is a fence the CPU waits on or the two queues serialising was not separated: cause not found.
- Skipping the sort makes the tracer 6.4 ms slower every second update and 2.2 ms every fourth (one run each, wide spreads, so the order of the two is not established), far more than the 0.36 ms net the sort costs: the sort's coherence is worth more than its price.
- Pipelining on one queue (`p`) is 0.68 ms (4%) under `s`, inside the spread of both (one run each), and would add an update of latency to the response; it was not tested for exactness and is not kept.
- c23k was not timed: c100 already decides all four.

The jobs held the card alone through `heavy --alone` but without `card.sh`'s baseline samples, so they are not counted under the earlier rule; `s` agrees with the counted 12.4 ms tracer.

## Suspect numbers not to use

A first run put all five variants in one Unity process (21:09, job e5): `s` read 781 ms per update (116 intervals) and 394 ms tracer (120 updates), 30 times the baseline, most likely because five 100,000-ray pools shared the 8 GB card (a short run with `sa` alone showed a 49 ms tracer, five variants 260 ms).
That run's Unity then hung at exit and was stopped, so it has no `tests.xml` and no pass or fail record.

## The exit hang [d3e8c]

Cause: the gate command buffer ran on the async queue without `CommandBufferExecutionFlags.AsyncCompute` (`Clear` resets the flags), so Unity logged an error and left the queue waiting.
Main never carried it: the async code existed only on `agentworld/audio-async-code`.
With the flag re-applied after each `Clear` and the gate and done buffers disposed, a gated run of all five variants (8 updates each) passed, Unity exited and `tests.xml` was written; so did each of the five single-variant jobs above (exit 0, passed).
