"""The Church's organ pedal with the room modes on (the default bank) against off: 12 s rendered headless and silent.

    PY=.context/venv/bin/python
    B=docs/benchmarks/room-modes-default-2026-12-01
    $PY $B/pedal.py take                  # the speech walk's take with its clip replaced by two pedal notes (PCM only)
    ~/.agentworld/bin/heavy --gpu -- $PY $B/pedal.py render      # PedalTake.Rewrite re-authenticates the take, then one render per variant (TakeBatch.Render)
    $PY $B/pedal.py plot                  # pedal-spectrogram.png beside this file

The take is the Church speech walk (.context/energy-audio/church/speech-walk/take: the Church's geometry, its Pipe organ as the source and a walking
listener); only its source clip is replaced, by C#0 (17.3 Hz) for 6 s then G0 (24.5 Hz) for 6 s, each with its
second harmonic. The renders use the live showcase's settings (persistent rays, 11,000 in flight, GPU audio, binaural);
`on` names the Church's default bank as PathLive does, `off` is `none`. Nothing plays: Unity runs with -disable-audio.
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'tools'))
HERE = Path(__file__).resolve().parent
WORK = ROOT / '.context/pedal'
OUT = Path('/mnt/c/Users/clark/aw/audio-raytracing/data/room-modes-default')   # renders write on the Windows drive: File.Replace fails on the WSL share
SOURCE = ROOT / '.context/energy-audio/church/speech-walk/take'
RATE, SECONDS = 44100, 12
NOTES = ((17.32, 0, 6), (24.50, 6, 12))
BANK = 'church.roommodes.bytes'   # PathLive.ChurchRoomModes
SETTINGS = dict(responseStepSamples=1024, speedOfSound=343.0, referenceDistance=1.0, minimumDistance=.1, tailSamples=6 * 44100,
                transitionSamples=512, delayFilter=1, listenerOutput=1, sincRadius=16, maximumDelaySeconds=6.0, maximumSignalEvents=4096,
                maximumPendingObservations=16, maximumResponsesPerBatch=4, useBvh=True, transport=1, synthesis=1, audioBackend=1,
                seed=0, diffractionFactor=1.0, airAbsorption=True, fftSize=1024, spectralHop=256, maxBounces=64, method=3,
                methodRays=512, methodRouletteFloor=1e-6, methodEdgeProbability=.5, specularDetectionRadius=2.0,
                pathPersistent=True, pathPopulation=11000, pathIterationCap=16, pathEdgeSliceUpdates=4, renderSeconds=SECONDS)
VARIANTS = {'on': dict(SETTINGS, roomModesBank=BANK), 'off': dict(SETTINGS, roomModesBank='none')}


def take():
    shutil.rmtree(WORK / 'take', ignore_errors=True)
    shutil.copytree(SOURCE, WORK / 'take')
    clip = np.fromfile(SOURCE / 'clip-0.f32', '<f4')
    t = np.arange(len(clip)) / RATE
    x = np.zeros(len(clip))
    for f, a, b in NOTES:
        envelope = np.clip(np.minimum(t - a, b - t) / .3, 0, 1)
        x += envelope * (np.sin(2 * np.pi * f * t) + .5 * np.sin(4 * np.pi * f * t))
    (.5 * x / np.abs(x).max()).astype('<f4').tofile(WORK / 'take/clip-0.f32')


def render():
    import heavy_guard as hg
    import method_runs as mr
    mr.LOGS = WORK / 'logs'; mr.LOGS.mkdir(parents=True, exist_ok=True)
    # the take's manifest authenticates its clip: PedalTake.Rewrite gives it the new clip's hash and its scene hash
    mr.launch('pedal-take', ['-executeMethod', 'PedalTake.Rewrite', '-pedalTake', hg.host_path((WORK / 'take').resolve())])
    for name, settings in VARIANTS.items():
        output = OUT / name
        shutil.rmtree(output, ignore_errors=True)
        job = dict(take=hg.host_path((WORK / 'take').resolve()), output=hg.host_path(output),
                   shader='Assets/Resources/Acoustics/PathMethod.compute', settings=settings, workFraction=.5)
        path = WORK / f'{name}.job.json'
        path.write_text(json.dumps(job, indent=1) + '\n')
        logs, resources = mr.launch(f'pedal-{name}', ['-executeMethod', 'TakeBatch.Render', '-takeJob', str(path)])
        if resources['exitCode'] != 0:
            raise SystemExit(f'{name} failed; see {logs}/unity.log')


def plot():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from scipy import signal
    from scipy.io import wavfile
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), gridspec_kw=dict(width_ratios=[2, 1]), constrained_layout=True)
    spectra, shown = {}, []
    for row, name in enumerate(VARIANTS):
        rate, x = wavfile.read(str(next((OUT / name).glob('listener-0*.wav'))))
        x = x.astype(np.float64) / (1 if x.dtype.kind == 'f' else 2 ** (8 * x.dtype.itemsize - 1))
        x = x.reshape(len(x), -1).mean(1)[:SECONDS * rate]
        f, t, s = signal.spectrogram(x, rate, nperseg=2 * rate, noverlap=rate * 3 // 2, nfft=8 * rate, scaling='spectrum')
        keep = (f >= 8) & (f <= 60)
        db = 10 * np.log10(s[keep] + 1e-20)
        spectra[name] = (f[keep], 10 * np.log10(np.mean(s[keep], 1) + 1e-20))
        shown.append((row, t, f[keep], db))
        axes[row, 0].set(title=f'modes {name}', ylabel='Hz', xlabel='s')
        for f0, a, b in NOTES:
            axes[row, 0].hlines(f0, a, b, colors='w', linestyles=':', lw=.8)
    top = max(d.max() for *_, d in shown)   # one colour scale for both, 70 dB deep
    for row, t, f, db in shown:
        image = axes[row, 0].pcolormesh(t, f, db, shading='auto', vmin=top - 70, vmax=top)
        fig.colorbar(image, ax=axes[row, 0], label='dB')
    for name, (f, db) in spectra.items():
        axes[0, 1].plot(f, db, label=f'modes {name}')
    axes[0, 1].set(title='12 s mean spectrum', xlabel='Hz', ylabel='dB'); axes[0, 1].legend()
    axes[1, 1].plot(spectra['on'][0], spectra['on'][1] - spectra['off'][1])
    axes[1, 1].set(title='on minus off', xlabel='Hz', ylabel='dB')
    for f0, _, _ in NOTES:
        for ax in axes[:, 1]:
            ax.axvline(f0, color='k', ls=':', lw=.8)
    fig.savefig(HERE / 'pedal-spectrogram.png', dpi=110)
    for name, (f, db) in spectra.items():
        print(name, {f0: round(float(db[np.argmin(abs(f - f0))]), 1) for f0, _, _ in NOTES})


if __name__ == '__main__':
    {'take': take, 'render': render, 'plot': plot}[sys.argv[1]]()
