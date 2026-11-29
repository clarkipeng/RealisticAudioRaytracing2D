# Agent mechanics

Judgment lives in `TASTE.md`; the map is the README "Repository map".

- Run Unity tests only through `tools/unity_tests.py`, which wraps `tools/heavy_guard.py` (one heavy job machine-wide, memory-capped); the tiers and commands are in the README "Checks".
- Tests never play audio: output stays muted through `AudioManager.muteOutput` (README "Checks").
