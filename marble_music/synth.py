# SPDX-License-Identifier: GPL-3.0-or-later
"""A small mallet-instrument synthesizer for the marble strikes.

Needs only numpy (bundled with Blender). Each note is additive synthesis:
a few decaying sine partials tuned like a marimba, xylophone, vibraphone,
glockenspiel or music box, plus a short mallet click. Notes are panned
left/right by where their key sits, then a light convolution reverb is
added. The audio starts at t = 0 of the song, so the strip lines up with
the animation sample-exactly.
"""

from __future__ import annotations

import math
import os
import tempfile
import wave
from dataclasses import dataclass
from typing import Callable, Optional, Sequence

import numpy as np


@dataclass(frozen=True)
class Timbre:
    label: str
    partials: tuple  # (frequency ratio, amplitude, decay seconds at middle C)
    click: float = 0.0  # level of the mallet noise burst
    octave: int = 0  # sounding octave shift (xylophone and glockenspiel sound higher)
    tremolo: Optional[tuple] = None  # (rate Hz, depth 0..1)
    decay_tilt: float = 0.45  # how much faster high notes die away


TIMBRES = {
    "MARIMBA": Timbre("Marimba", ((1.0, 1.0, 1.6), (3.93, 0.32, 0.38), (9.94, 0.10, 0.12)), click=0.05),
    "XYLOPHONE": Timbre("Xylophone", ((1.0, 1.0, 0.7), (3.0, 0.5, 0.28), (6.07, 0.18, 0.10)), click=0.09, octave=1),
    "VIBRAPHONE": Timbre(
        "Vibraphone", ((1.0, 1.0, 3.2), (4.0, 0.22, 0.9), (10.0, 0.05, 0.25)), click=0.025, tremolo=(5.2, 0.35)
    ),
    "GLOCKENSPIEL": Timbre(
        "Glockenspiel", ((1.0, 1.0, 2.2), (2.76, 0.42, 0.9), (5.40, 0.20, 0.45), (8.93, 0.09, 0.22)), click=0.06, octave=1
    ),
    "MUSIC_BOX": Timbre(
        "Music box", ((1.0, 1.0, 1.4), (2.0, 0.30, 0.7), (3.0, 0.16, 0.4), (4.2, 0.10, 0.18)), click=0.035, octave=1
    ),
    "SINE": Timbre("Soft sine", ((1.0, 1.0, 1.2),)),
}

MAX_VOICE_SECONDS = 8.0


def pitch_to_hz(pitch: float) -> float:
    return 440.0 * 2.0 ** ((pitch - 69.0) / 12.0)


def pan_for_x(x: float, x_min: float, x_max: float, width: float = 0.8) -> float:
    """Stereo position in [-width, width] for a key at *x*."""
    if x_max - x_min < 1e-9:
        return 0.0
    return max(-1.0, min(1.0, ((x - x_min) / (x_max - x_min) * 2.0 - 1.0) * width))


def _voice(pitch: int, timbre: Timbre, sr: int):
    """(fundamental, overtones) waveforms for one strike of *pitch*."""
    f0 = pitch_to_hz(pitch) * 2.0 ** timbre.octave
    tilt = (261.63 / f0) ** timbre.decay_tilt
    decays = [min(MAX_VOICE_SECONDS, max(0.04, d * tilt)) for _, _, d in timbre.partials]
    n = int(sr * min(MAX_VOICE_SECONDS, 5.0 * max(decays))) + 1
    t = np.arange(n, dtype=np.float64) / sr
    fund = np.zeros(n)
    over = np.zeros(n)
    for k, ((ratio, amp, _), decay) in enumerate(zip(timbre.partials, decays)):
        freq = f0 * ratio
        if freq >= 0.45 * sr:  # skip partials above Nyquist to avoid aliasing
            continue
        partial = amp * np.sin(2.0 * math.pi * freq * t) * np.exp(-t / decay)
        if k == 0:
            fund += partial
        else:
            over += partial
    if timbre.click > 0.0:
        m = min(n, int(0.03 * sr))
        rng = np.random.default_rng(1000 + pitch)
        burst = rng.standard_normal(m + 1)
        burst = np.diff(burst) * np.exp(-t[:m] / 0.003)  # high-passed, very short
        over[:m] += timbre.click * burst
    if timbre.tremolo:
        rate, depth = timbre.tremolo
        wobble = 1.0 - depth * 0.5 * (1.0 - np.cos(2.0 * math.pi * rate * t))
        fund *= wobble
        over *= wobble
    attack = max(2, int(0.0015 * sr))  # 1.5 ms fade-in: no click at the onset
    ramp = np.linspace(0.0, 1.0, attack)
    fund[:attack] *= ramp
    over[:attack] *= ramp
    return fund.astype(np.float32), over.astype(np.float32)


def _reverb_ir(sr: int, seconds: float = 2.0, decay: float = 0.42, seed: int = 7) -> np.ndarray:
    """Stereo impulse response: filtered noise with an exponential tail."""
    n = int(sr * seconds)
    t = np.arange(n) / sr
    rng = np.random.default_rng(seed)
    kernel = np.ones(6) / 6.0  # gentle low-pass so the tail is not hissy
    ir = np.stack([np.convolve(rng.standard_normal(n), kernel, mode="same") for _ in range(2)], axis=1)
    ir *= np.exp(-t / decay)[:, None]
    ir = np.concatenate([np.zeros((int(0.012 * sr), 2)), ir])  # 12 ms pre-delay
    ir /= np.sqrt(np.sum(ir * ir, axis=0, keepdims=True))
    return ir


def _fft_convolve_add(x: np.ndarray, h: np.ndarray, out: np.ndarray, gain: float, block: int = 1 << 16) -> None:
    """out[:len(x) + len(h) - 1] += gain * (x convolved with h), by overlap-add in blocks."""
    m = len(h)
    nfft = 1 << int(math.ceil(math.log2(block + m - 1)))
    spectrum = np.fft.rfft(h, nfft)
    for start in range(0, len(x), block):
        seg = x[start:start + block]
        y = np.fft.irfft(np.fft.rfft(seg, nfft) * spectrum, nfft)[: len(seg) + m - 1]
        out[start:start + len(y)] += (gain * y).astype(np.float32)


def _chunks(n: int, size: int = 1 << 20):
    for start in range(0, n, size):
        yield start, min(n, start + size)


def render(
    notes: Sequence,
    *,
    pans: Optional[Sequence[float]] = None,
    sample_rate: int = 48000,
    timbre: str = "MARIMBA",
    reverb: float = 0.25,
    volume: float = 0.9,
    tail: float = 1.0,
    progress: Optional[Callable[[float], None]] = None,
) -> np.ndarray:
    """Render *notes* (objects with start, pitch, velocity) to a float32 (frames, 2) array."""
    if timbre not in TIMBRES:
        raise ValueError(f"unknown timbre {timbre!r}")
    if sample_rate <= 0 or tail < 0:
        raise ValueError("sample_rate must be positive and tail non-negative")
    tb = TIMBRES[timbre]
    sr = int(sample_rate)
    notes = list(notes)
    pans = list(pans) if pans is not None else [0.0] * len(notes)
    if len(pans) != len(notes):
        raise ValueError("pans must match notes")
    if not notes:
        return np.zeros((int(sr * tail), 2), dtype=np.float32)

    voices = {pitch: _voice(pitch, tb, sr) for pitch in sorted({n.pitch for n in notes})}
    starts = [max(0, int(round(n.start * sr))) for n in notes]
    length = max(s + len(voices[n.pitch][0]) for s, n in zip(starts, notes)) + int(sr * tail)
    ir = _reverb_ir(sr) if reverb > 0.0 else None
    # One float32 buffer holds the dry mix plus room for the reverb tail.
    out = np.zeros((length + (len(ir) - 1 if ir is not None else 0), 2), dtype=np.float32)

    step = max(1, len(notes) // 50)
    for i, (note, start, pan) in enumerate(zip(notes, starts, pans)):
        fund, over = voices[note.pitch]
        vel = max(1, min(127, int(note.velocity))) / 127.0
        signal = (0.2 * vel ** 1.4) * (fund + (0.35 + 0.65 * vel) * over)
        angle = (max(-1.0, min(1.0, pan)) + 1.0) * math.pi / 4.0
        end = start + len(signal)
        out[start:end, 0] += math.cos(angle) * signal
        out[start:end, 1] += math.sin(angle) * signal
        if progress and i % step == 0:
            progress(0.7 * i / len(notes))

    if ir is not None:
        mono = 0.5 * (out[:length, 0] + out[:length, 1])
        for channel in range(2):
            _fft_convolve_add(mono, ir[:, channel], out[:, channel], 0.6 * reverb)
        del mono
    if progress:
        progress(0.9)
    peak = max(float(np.max(np.abs(out[a:b]))) for a, b in _chunks(len(out)))
    if peak > 0.0:
        out *= (0.89 * max(0.0, min(1.0, volume))) / peak
        # Trim the silent end of the reverb tail.
        if ir is not None:
            last = length
            for a, b in reversed(list(_chunks(len(out)))):
                loud = np.nonzero(np.max(np.abs(out[a:b]), axis=1) > 1e-4)[0]
                if len(loud):
                    last = max(length, a + int(loud[-1]))
                    break
            out = out[: min(len(out), last + int(0.1 * sr))]
    if progress:
        progress(0.95)
    return out


def write_wav(path: str, samples: np.ndarray, sample_rate: int = 48000) -> None:
    """Write float samples (frames, channels) as 16-bit PCM WAV, chunk by chunk.

    The data goes to a new temporary file that then replaces *path*, so a
    symlink at *path* is replaced rather than followed, and a failed write
    never leaves a half-written file behind.
    """
    data = np.asarray(samples)
    if data.ndim == 1:
        data = data[:, None]
    folder = os.path.dirname(os.path.abspath(path))
    handle, tmp = tempfile.mkstemp(prefix=".mm_", suffix=".wav", dir=folder)
    try:
        with os.fdopen(handle, "wb") as raw, wave.open(raw, "wb") as fh:
            fh.setnchannels(data.shape[1])
            fh.setsampwidth(2)
            fh.setframerate(int(sample_rate))
            for a, b in _chunks(len(data)):
                pcm = np.round(np.clip(data[a:b], -1.0, 1.0) * 32767.0).astype("<i2")
                fh.writeframes(pcm.tobytes())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


__all__ = ["TIMBRES", "Timbre", "pan_for_x", "pitch_to_hz", "render", "write_wav"]
