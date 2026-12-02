# Room modes on by default in the Church (2026-12-01)

The live Church now plays its room modes below the Schroeder frequency without a flag.
The bank ships as `Assets/StreamingAssets/church.roommodes.bytes` (29 MB, Git LFS) with its sidecar `.json` (geometry hash and the 57 object poses).

## How it ships

The full bank is 71 MiB (491 modes up to 46 Hz); the renderer reads only up to the crossover's top (32.1 Hz, 190 modes), so `tools/room_modes_unity.py church` cuts it there and writes it, with the sidecar, into StreamingAssets.
Cutting keeps one source of truth (the bake) and needs no build step; baking at build time would put a 10 minute solid bake in every build, and an uncut LFS file would ship 42 MiB nobody reads.
The cut keeps the modes up to the first one above 1.01 times the baked crossover's top, because the renderer's Schroeder frequency is 0.17% above the bake's.
`.gitattributes` tracks `Assets/StreamingAssets/*.roommodes.bytes` with LFS.

## One path, loud failures

`PathLive.Scenes` names each scene's bank: the Church its own, the Train station none (off by definition).
`-roomModes PATH` overrides it and `-roomModes none` turns it off.
A bank that is missing, unreadable or baked for other geometry throws; a door open (a pose that differs from the baked one) is the one defined state where the modes are off (`RoomModes.Applies`).
A live scene now carries its geometry hash (`AcousticTake.Writer.GeometryHash`), so the sidecar's key is checked in the game as in a take.
`TakeChecks.ChurchDefaultsToItsRoomModes` fails if the default bank is a missing file, a Git LFS pointer, or baked for another geometry than the Church's now.

## Cost

Measured earlier (`docs/benchmarks/bass-and-diffraction-2026-11-22/README.md`): in the Church the modes cost 1.72 ms of GPU kernels plus 0.05 ms of CPU per update, fenced.
The live 100,000 ray timing, modes on against off (`run.sh`, 120 updates each), is pending a clean card: both alone runs shared the GPU with another project's Unity.exe, so their numbers are not used.
Unity exited 0 and wrote tests.xml in both (1 passed), so the exit hang is not on this branch.

| run id | other Unity.exe on the card | audio median off / on (ms) |
|---|---|---|
| 20261202-060119 | pid 38468 from before the run, card 61-70 % | 24.78 / 57.64 |
| 20261202-061510 | pid 4228 during the run, card 84 % | 5.54 / 9.66 |

The clean 2026-11-30 run had 3.27 ms of audio at 100,000 rays.

## The organ pedal, modes on against off

`pedal.py`: the Church speech walk's take with its Pipe organ playing C#0 (17.3 Hz) for 6 s then G0 (24.5 Hz) for 6 s, rendered headless and silent for 12 s with the live showcase's settings, once with the default bank and once with `none`.
The listener walks; the spectrogram is of the left and right channels averaged.

![pedal spectrogram](pedal-spectrogram.png)

Level in the 12 s mean spectrum at the note's frequency:

| note | modes off | modes on | added |
|---|---|---|---|
| 17.32 Hz | -49.6 dB | -32.6 dB | +17.0 dB |
| 24.50 Hz | -45.7 dB | -38.6 dB | +7.1 dB |

Without the modes the renderer plays the 125 Hz band's geometric envelope below 125 Hz; with them the Church's resonances carry the pedal.
