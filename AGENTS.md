# Agent mechanics

Judgment lives in `TASTE.md`; the map is the README "Repository map".

- Run Unity tests only through `tools/unity_tests.py`: on the PC it hands the job to the lab's GPU gate (`tools/heavy_guard.py` `gpu_gate`), on the Mac `heavy_guard.py` runs one heavy job at a time under a memory cap; the tiers and commands are in the README "Checks".
- Tests never play audio: output stays muted through `AudioManager.muteOutput` (README "Checks").
