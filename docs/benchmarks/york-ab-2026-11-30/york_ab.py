"""Blind A/B listening page: our Church against the measured York Minster response.

    export UV_LINK_MODE=hardlink
    G=~/.agentworld/bin/gpu; S=docs/benchmarks/york-ab-2026-11-30/york_ab.py
    $G nice -n 10 uv run --no-project --with numpy python -I $S takes    # Unity: the static take
    $G nice -n 10 uv run --no-project --with numpy python -I $S render   # Unity: our impulse response
    uv run --no-project --with numpy --with scipy --with pyloudnorm python -I $S page OUT_DIR  # clips, checks, index.html

York Minster (stereo ORTF, source under the tower, receiver in the nave centre, 23.69 m, 140,000 m^3) is the
OpenAIR library's (Audiolab, University of York) minster1_000_ortf_48k.wav, CC BY 4.0; the dry recordings are
OpenAIR's too (speech-macbeth "Speech - Core Take", handel-trumpet tr-1888-piece3-st, operatic-voice). Expected in
.context/york-ab/downloads (not in the repository): york-minster-ortf.wav, speech-core.wav, trumpet-piece3.wav, singing.wav.

Our side is the Church's binaural impulse response at the same source distance: the organ (0, 5, 18) and a listener
at (0, 2.65, -5.57), doors closed, rendered by the path method with the settings the live showcase uses
(PathLive.Configure: persistent rays under population control, the denoiser, binaural, 6 s horizon, PathMethod.compute).
The room is static, so the take plays its unit sample after DELAY seconds, once the rays in flight have filled
the room (a horizon of updates), and the impulse response is the output from that moment.
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
WORK = ROOT / '.context/york-ab'
sys.path.insert(0, str(ROOT / 'tools'))

LISTENER = (0.0, 2.65, -5.57)   # 23.69 m from the organ at (0, 5, 18)
DELAY, IR_SECONDS, HORIZON = 7.0, 6.0, 6.0
RATE = 48000
TARGET_LUFS = -26.0   # integrated, ITU-R BS.1770 (pyloudnorm); both clips of a pair are set to this (within 0.01 LU)
TAIL = 6.0            # every clip is the dry signal plus this many seconds, with the last 0.5 s faded out
SIGNALS = [('speech', 'speech-core.wav', 14.0), ('trumpet', 'trumpet-piece3.wav', 14.0), ('singing', 'singing.wav', None)]
LABELS = {'speech': 'Speech', 'trumpet': 'Trumpet', 'singing': 'Singing'}
TAKE = Path('/mnt/c/Users/clark/aw/audio-raytracing/data/church-speech-walk')   # the Church speech walk's take (the geometry)


def windows(path):
    return subprocess.run(['wslpath', '-w', str(path)], capture_output=True, text=True, check=True).stdout.strip()


def unity_dir():
    import heavy_guard as hg
    return hg.WORKTREE_WORK / 'york-ab'


def guarded(name, arguments):
    import method_runs as mr
    mr.LOGS = WORK / 'logs'
    mr.LOGS.mkdir(parents=True, exist_ok=True)
    logs, resources = mr.launch(name, arguments)
    if resources['exitCode'] != 0:
        raise SystemExit(f'{name} failed; see {logs}/unity.log')


def takes():
    out = unity_dir() / 'take'
    if out.exists():
        raise SystemExit(f'{out} exists; remove it to derive again.')
    out.parent.mkdir(parents=True, exist_ok=True)
    guarded('york-take', ['-quit', '-executeMethod', 'StaticImpulseTake.Derive', '-impulseTake', windows(TAKE), '-impulseOutput', windows(out),
                          '-impulseSample', '0', '-impulseListener', ','.join(map(str, LISTENER)), '-impulseDelay', str(DELAY),
                          '-impulseSeconds', str(IR_SECONDS)])


def settings():
    """PathLive.Configure's settings, offline: the same fields, the take's rate and horizon."""
    return dict(responseStepSamples=1024, speedOfSound=343.0, referenceDistance=1.0, minimumDistance=.1, tailSamples=int(HORIZON * 44100),
                transitionSamples=512, delayFilter=1, listenerOutput=1, sincRadius=16, maximumDelaySeconds=HORIZON, maximumSignalEvents=4096,
                maximumPendingObservations=16, maximumResponsesPerBatch=2, useBvh=True, transport=1, synthesis=1, audioBackend=1, seed=0,
                airAbsorption=True, fftSize=1024, spectralHop=256, maxBounces=64, method=3, methodRays=512, methodRouletteFloor=1e-6,
                methodEdgeProbability=.5, specularDetectionRadius=2.0, pathPersistent=True, pathPopulation=23000, pathDenoise=True,
                pathEdgeSliceUpdates=4, pathIterationCap=16)


def render():
    base, out = unity_dir(), unity_dir() / 'render'
    if out.exists():
        raise SystemExit(f'{out} exists; remove it to render again.')
    job = dict(take=windows(base / 'take'), output=windows(out), shader='Assets/Resources/Acoustics/PathMethod.compute', settings=settings(), workFraction=.5)
    (base / 'render.job.json').write_text(json.dumps(job, indent=1) + '\n')
    guarded('york-render', ['-executeMethod', 'TakeBatch.Render', '-takeJob', str(base / 'render.job.json')])
    (WORK / 'ir').mkdir(parents=True, exist_ok=True)
    subprocess.run(['cp', '-r', str(out), str(WORK / 'ir/church-render')], check=True)


# ------------------------------------------------------------------ the page

def read(path):
    """Any PCM/float WAV as float64 [samples, channels] and its rate."""
    import numpy as np
    from scipy.io import wavfile
    rate, x = wavfile.read(path)
    x = x.astype(np.float64) / (2.0 ** (8 * x.itemsize - 1) if x.dtype.kind == 'i' else 1)
    return (x[:, None] if x.ndim == 1 else x), rate


def resample(x, rate):
    from math import gcd
    from scipy.signal import resample_poly
    g = gcd(RATE, rate)
    return x if rate == RATE else resample_poly(x, RATE // g, rate // g, axis=0)


def prepare(ir, start_ms=5, floor_db=-30):
    """The response from start_ms before its direct sound (the first sample within floor_db of the peak), so both begin alike."""
    import numpy as np
    m = np.abs(ir).max(axis=1)
    return ir[max(0, int(np.argmax(m >= m.max() * 10 ** (floor_db / 20))) - int(start_ms * RATE / 1000)):]


def render_ir():
    """Our binaural IR: the render's output from the unit sample's moment, resampled to RATE."""
    x, rate = read(WORK / 'ir/church-render/listener-0.wav')
    return resample(x[int(round(DELAY * rate)):int(round((DELAY + IR_SECONDS) * rate))], rate)


def clip(dry, ir, meter):
    """dry * ir, cut to the dry length plus TAIL, faded out, and set to TARGET_LUFS."""
    import numpy as np
    from scipy.signal import fftconvolve
    wet = np.stack([fftconvolve(dry[:, 0], ir[:, c]) for c in range(ir.shape[1])], axis=1)[:len(dry) + int(TAIL * RATE)]
    y = np.zeros((len(dry) + int(TAIL * RATE), wet.shape[1]))   # both rooms' clips exactly this long: a shorter IR must not show in the player
    y[:len(wet)] = wet
    y[-RATE // 2:] *= np.linspace(1, 0, RATE // 2)[:, None]
    for _ in range(4):   # the absolute gate (-70 LUFS) moves with the gain, so converge
        y = y * 10 ** ((TARGET_LUFS - meter.integrated_loudness(y)) / 20)
    return y


def stats(y, meter):
    import numpy as np
    blocks = np.abs(y[:len(y) // 4800 * 4800]).max(axis=1).reshape(-1, 4800)
    return dict(seconds=round(len(y) / RATE, 3), channels=y.shape[1], peak_dbfs=round(20 * np.log10(np.abs(y).max()), 2),
                rms_dbfs=round(20 * np.log10(np.sqrt((y ** 2).mean())), 2), lufs=round(meter.integrated_loudness(y), 2),
                clipped_samples=int((np.abs(y) >= .999).sum()), silent_100ms_blocks=int((blocks.max(axis=1) < 1e-4).sum()), blocks=len(blocks),
                first_silent_s=round(float(np.argmax(blocks.max(axis=1) < 1e-4)) / 10, 1) if (blocks.max(axis=1) < 1e-4).any() else None)


def page(out):
    import numpy as np
    import pyloudnorm
    from scipy.io import wavfile
    out = Path(out)
    (out / 'audio').mkdir(parents=True, exist_ok=True)
    meter = pyloudnorm.Meter(RATE)
    irs = {'york': prepare(read(WORK / 'downloads/york-minster-ortf.wav')[0]), 'church': prepare(render_ir())}
    report = {'ir': {n: dict(seconds=round(len(v) / RATE, 3), channels=v.shape[1], peak=float(np.abs(v).max())) for n, v in irs.items()}}
    items = []
    for name, file, seconds in SIGNALS:
        dry, rate = read(WORK / 'downloads' / file)
        dry = resample(dry[:, :1], rate)
        if seconds:   # the loudest window, in quarter-second steps
            n = int(seconds * RATE)
            c = np.concatenate([[0], np.cumsum(dry[:, 0] ** 2)])[::RATE // 4]   # cumulative energy per quarter second
            w = int(seconds * 4)
            dry = dry[int(np.argmax(c[w:] - c[:-w])) * (RATE // 4):][:n]
        dry = dry / np.abs(dry).max() * .5
        files = {}
        for who, letter in (('york', 'a'), ('church', 'b')):
            y = np.round(clip(dry, irs[who], meter) * 32767) / 32767
            files[who] = f'audio/{name}-{letter}.wav'
            wavfile.write(out / files[who], RATE, (y * 32767).astype('<i2'))
            report[f'{name}-{who}'] = stats(y, meter)
        items.append(dict(id=name, label=LABELS[name], **files))
    (out / 'index.html').write_text((HERE / 'index.html').read_text().replace('/*ITEMS*/[]', json.dumps(items)))
    (WORK / 'checks.json').write_text(json.dumps(report, indent=1) + '\n')
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    {'takes': takes, 'render': render, 'page': lambda: page(sys.argv[2])}[sys.argv[1]]()
