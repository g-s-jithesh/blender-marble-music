import time
import wave

import numpy as np
import pytest

from marble_music import demo, synth
from marble_music.midi import Note


def onset(channel, sr, threshold=0.02):
    idx = np.nonzero(np.abs(channel) > threshold * np.max(np.abs(channel)))[0]
    return idx[0] / sr


@pytest.mark.parametrize("timbre", list(synth.TIMBRES))
def test_onsets_line_up_with_note_times(timbre):
    sr = 48000
    audio = synth.render([Note(0.5, 0.7, 60, 100)], timbre=timbre, reverb=0.0, sample_rate=sr)
    assert audio.dtype == np.float32 and audio.shape[1] == 2
    assert abs(onset(audio[:, 0], sr) - 0.5) < 0.003
    assert np.max(np.abs(audio)) == pytest.approx(0.89 * 0.9, rel=1e-4)


def test_two_notes_keep_their_spacing_with_reverb():
    sr = 44100
    audio = synth.render([Note(0.25, 0.3, 72, 110), Note(1.25, 1.3, 72, 110)], reverb=0.3, sample_rate=sr)
    env = np.abs(audio[:, 0])
    first = onset(audio[:, 0], sr)
    later = np.nonzero(env[int(1.2 * sr):] > 0.5 * env.max())[0][0] / sr + 1.2
    assert abs(first - 0.25) < 0.003 and abs(later - 1.25) < 0.01


def test_pan_follows_key_position():
    left = synth.render([Note(0, 0.1, 60, 100)], pans=[-0.8], reverb=0.0)
    right = synth.render([Note(0, 0.1, 60, 100)], pans=[0.8], reverb=0.0)
    assert np.sum(left[:, 0] ** 2) > 5 * np.sum(left[:, 1] ** 2)
    assert np.sum(right[:, 1] ** 2) > 5 * np.sum(right[:, 0] ** 2)
    assert synth.pan_for_x(-2, -2, 2) == -0.8 and synth.pan_for_x(0, -2, 2) == 0.0
    assert synth.pan_for_x(1, 1, 1) == 0.0


def test_velocity_scales_loudness():
    soft = synth.render([Note(0, 0.1, 60, 30), Note(1, 1.1, 60, 120)], reverb=0.0)
    sr = 48000
    assert np.max(np.abs(soft[: sr])) < 0.4 * np.max(np.abs(soft[sr: 2 * sr]))


def test_empty_and_bad_input():
    assert synth.render([]).shape[1] == 2
    with pytest.raises(ValueError):
        synth.render([Note(0, 1, 60)], timbre="KAZOO")
    with pytest.raises(ValueError):
        synth.render([Note(0, 1, 60)], pans=[0, 0])


def test_wav_roundtrip(tmp_path):
    audio = synth.render([Note(0.1, 0.2, 64, 90)], reverb=0.1, sample_rate=22050)
    path = tmp_path / "out.wav"
    synth.write_wav(str(path), audio, 22050)
    with wave.open(str(path)) as fh:
        assert fh.getnchannels() == 2 and fh.getsampwidth() == 2 and fh.getframerate() == 22050
        assert fh.getnframes() == len(audio)


def test_demo_renders_quickly():
    notes = demo.bach_prelude()
    t = time.time()
    audio = synth.render(notes, reverb=0.25)
    assert time.time() - t < 20
    assert len(audio) / 48000 > notes[-1].start
