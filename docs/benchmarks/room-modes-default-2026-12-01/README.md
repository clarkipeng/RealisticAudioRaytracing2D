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
The live 100,000 ray timing on main (2120bd6), modes off against on, medians over 120 updates each, interleaved (`run.sh`, one gated alone job, run id 20261202-124121):

| per update | modes off | modes on | added |
|---|---|---|---|
| tracer | 13.02 ms [12.04-19.22] | 13.22 ms [11.97-19.42] | +0.20 ms |
| audio | 17.30 ms [5.02-712.02] | 17.00 ms [5.16-753.48] | -0.30 ms (noise) |
| CPU calls | 0.56 ms [0.42-0.74] | 0.72 ms [0.50-1.05] | +0.16 ms |

The modes add 0.06 ms in total at the medians (tracer plus audio plus CPU calls), within the run's noise: the audio line moves 0.3 ms the wrong way and ranges over hundreds of ms in both variants.
The card log shows no other Unity.exe from before the run's start to its end (one Unity.exe, pid 21608, sampled while it ran; the earlier pid 38228 had ended), and Unity exited 0 and wrote tests.xml (1 passed).
The audio median is 17 ms against 3.27 ms in the clean 2026-11-30 run, in both variants, so something other than Unity loaded the GPU or the machine; neither variant fits the 21.3 ms period, and this run says nothing against the modes.
Two earlier runs (20261202-060119, 20261202-061510) overlapped another project's Unity.exe and are not used.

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
