# TODO

One line per thing to do: the date asked, then what must be true when it is done. The agent removes a line in the PR that does it.

- 2026-11-30: (PI) "audio raytraing ewwe can run right": The audio raytracer can run (the PI asked whether it can).
- 2026-12-01: (PI) "sounds the same icl": The station's audio underruns (which follow main-thread stalls, not readback depth; at 8,000 rays per source depth 1 underran 3/8 runs, depth 3 4/8) are traced to their main-thread cause, and PR #13 (notebook-only, branch experiment/batches-in-flight) merges on its checks (the York Minster blind A/B read "sounds the same").
- 2026-12-04: (PI) "so much wasted compute and tokens I hate this shit": A restart or low-memory reaper kill of a job is reported once and not resubmitted, the next attempt is one station run (not three) reusing the existing build, and each shell or background job reports what it waits on and when it last printed, stopping any silent for over an hour (waiting on: heavy keeping its queue across restarts, in overworld/TODO.md, and gaming-pc's queue to free memory).
