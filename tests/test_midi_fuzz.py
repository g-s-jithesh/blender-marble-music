# SPDX-License-Identifier: GPL-3.0-or-later
"""Differential, property and robustness fuzz tests for ``marble_music.midi``.

Every random case is derived from a fixed seed, so a failure is reproduced by
re-running its test id, e.g.
``pytest "tests/test_midi_fuzz.py::test_mido_written_files_match_mido[17]"``.

Oracles
  * mido (when installed) reads the very same bytes. Its messages are turned into
    the expected result by an exact (``Fraction``) model of the tempo map and of
    FIFO note pairing, and that tempo model is itself cross-checked against
    mido's own tick -> seconds playback timing.
  * For SMPTE division and format 2, where mido's timing does not apply, the model
    is computed from the generated events (mido still confirms the bytes decode to
    those events).

The generators avoid the documented, intentional differences from mido:
End-of-Track is always the last event of a track, running status is never used
right after SysEx or system-common messages, and format 2 timing never comes
from mido. They also avoid a mido 1.3.3 bug: it reads the delta time of an
unknown meta event as 0, so unknown metas are only generated at delta 0.
"""

import bisect
import io
import math
import random
import re
import signal
import string
import struct
import threading
import time
from collections import Counter, deque
from contextlib import contextmanager
from dataclasses import dataclass, replace
from fractions import Fraction

import pytest

from marble_music import midi
from marble_music.midi import DEFAULT_TEMPO, DRUM_CHANNEL, MidiData, MidiError, Note, parse_midi, select_notes

try:
    import mido
    from mido.midifiles.meta import build_meta_message
except ImportError:  # the add-on is dependency-free; only the oracle needs mido
    mido = None

needs_mido = pytest.mark.skipif(mido is None, reason="mido is not installed")

TOL = 1e-6  # seconds

CHANNEL_STATUS = {
    "note_off": 0x80, "note_on": 0x90, "polytouch": 0xA0, "control_change": 0xB0,
    "program_change": 0xC0, "aftertouch": 0xD0, "pitchwheel": 0xE0,
}
TEXT_META = (0x01, 0x02, 0x04, 0x05, 0x06, 0x07)  # text, copyright, instrument, lyrics, marker, cue
UNKNOWN_META = tuple(range(0x60, 0x70))  # meta types neither mido nor parse_midi knows
# Track names decode identically as Latin-1 (mido) and UTF-8-else-Latin-1 (parse_midi).
NAMES = ["Piano", "Bass", "Drums", "Lead Synth", "Str. 2", "Gitarre \xfcber", "Pad #3", "x"]


# --------------------------------------------------------------------------
# Random songs
# --------------------------------------------------------------------------
#
# A song is a list of tracks; a track is a list of (absolute_tick, msg) in file
# order, where msg is a plain tuple such as ("note_on", channel, note, velocity),
# ("meta", type_byte, payload_bytes) or ("sysex", data_tuple).


@dataclass(frozen=True)
class Song:
    fmt: int
    division: int  # the raw MThd division word
    tracks: list
    ends: list  # End-of-Track tick of each track
    eot: list  # whether End-of-Track is written (else the chunk just ends)


def _tempo(rng):
    r = rng.random()
    if r < 0.7:
        return rng.randint(200_000, 1_500_000)
    if r < 0.85:
        return rng.randint(1, 60_000)  # absurdly fast
    return rng.randint(1_500_000, 0xFFFFFF)  # very slow, up to the 24-bit maximum


def _text(rng, n):
    return "".join(rng.choice(string.ascii_letters + string.digits + " .-#") for _ in range(n)).encode("ascii")


def gen_song(rng, fmt, *, division=None, small=False):
    ntracks = 1 if fmt == 0 else rng.randint(1, 3 if small else 5)
    if division is None:
        division = rng.randint(24, 960) if rng.random() < 0.85 else rng.choice([1, 3, 96, 480, 1000, 0x7FFF])
        beat = division
    else:  # SMPTE: about half a second
        beat = max(1, (256 - (division >> 8)) * (division & 0xFF) // 2)
    length = beat * rng.choice([1, 4, 16, 48])
    scale = 0.2 if small else 1.0

    def count(hi):
        return rng.randint(0, max(1, int(hi * scale)))

    raw = [[] for _ in range(ntracks)]

    def add(ti, tick, msg):
        raw[ti].append((tick, rng.random(), msg))  # random order among same-tick events

    # Tempo map: an initial tempo, then changes in random tracks, some sharing a tick.
    tempo_ticks = []
    if rng.random() < 0.75:
        add(0, 0, ("meta", 0x51, _tempo(rng).to_bytes(3, "big")))
        tempo_ticks.append(0)
    for _ in range(rng.choice([0, 1, 2, 3, 5, 8])):
        ti = 0 if rng.random() < 0.4 else rng.randrange(ntracks)
        tick = rng.choice(tempo_ticks) if tempo_ticks and rng.random() < 0.35 else rng.randint(0, length)
        tempo_ticks.append(tick)
        add(ti, tick, ("meta", 0x51, _tempo(rng).to_bytes(3, "big")))

    for ti in range(ntracks):
        if rng.random() < 0.06:
            continue  # an empty track (or one with only tempo changes)
        _gen_track(rng, add, ti, beat, length, count)

    tracks, ends = [], []
    for evs in raw:
        evs.sort(key=lambda e: (e[0], e[1]))
        events = [(tick, msg) for tick, _key, msg in evs]
        # mido 1.3.3 drops the delta time of unknown meta types when it reads a file
        # (build_meta_message ignores it), so keep those at delta 0 to keep mido a valid oracle.
        for i, (tick, msg) in enumerate(events):
            if msg[0] == "meta" and msg[1] in UNKNOWN_META:
                events[i] = (events[i - 1][0] if i else 0, msg)
        last = events[-1][0] if events else 0
        tracks.append(events)
        ends.append(last + (0 if rng.random() < 0.5 else rng.randint(1, 2 * beat)))
    return Song(fmt, division, tracks, ends, [True] * ntracks)


def _gen_track(rng, add, ti, beat, length, count):
    grid = rng.choice([1, 1, max(1, beat // 4), beat])  # coarse grids give many same-tick events

    def tick():
        return rng.randrange(0, length // grid + 1) * grid

    chans = rng.sample(range(16), rng.randint(1, 3))
    if DRUM_CHANNEL not in chans and rng.random() < 0.5:
        chans.append(DRUM_CHANNEL)
    # A few pitches only, so same-pitch notes overlap a lot.
    pitches = rng.sample(range(128), rng.randint(1, 5)) if rng.random() < 0.75 else list(range(128))

    if rng.random() < 0.6:
        add(ti, 0, ("meta", 0x03, rng.choice(NAMES).encode("latin-1")))
        if rng.random() < 0.25:
            add(ti, tick(), ("meta", 0x03, b"Second name"))
    for _ in range(count(40)):
        ch, pitch, start = rng.choice(chans), rng.choice(pitches), tick()
        add(ti, start, ("note_on", ch, pitch, rng.randint(1, 127)))
        off = start + rng.choice([0, grid, rng.randint(0, beat), rng.randint(0, 4 * beat)])
        r = rng.random()
        if r < 0.5:
            add(ti, off, ("note_off", ch, pitch, rng.randint(0, 127)))
        elif r < 0.9:
            add(ti, off, ("note_on", ch, pitch, 0))
        # else: no release of its own (closed by a later note-off or at End-of-Track)
    for _ in range(count(3)):  # stray note-offs
        add(ti, tick(), ("note_off", rng.choice(chans), rng.choice(pitches), 64))
    for _ in range(count(3)):
        add(ti, tick(), ("program_change", rng.choice(chans + [rng.randrange(16)]), rng.randrange(128)))
    for _ in range(count(6)):
        add(ti, tick(), ("control_change", rng.choice(chans), rng.randrange(128), rng.randrange(128)))
    for _ in range(count(3)):
        add(ti, tick(), ("pitchwheel", rng.choice(chans), rng.randint(-8192, 8191)))
    for _ in range(count(2)):
        add(ti, tick(), ("aftertouch", rng.choice(chans), rng.randrange(128)))
    for _ in range(count(2)):
        add(ti, tick(), ("polytouch", rng.choice(chans), rng.choice(pitches), rng.randrange(128)))
    for _ in range(count(2)):
        n = rng.randint(130, 300) if rng.random() < 0.2 else rng.randint(0, 6)  # >= 128: 2-byte length
        add(ti, tick(), ("sysex", tuple(rng.randrange(128) for _ in range(n))))
    for _ in range(count(3)):
        n = rng.randint(130, 300) if rng.random() < 0.15 else rng.randint(0, 24)
        add(ti, tick(), ("meta", rng.choice(TEXT_META), _text(rng, n)))
    if rng.random() < 0.3:
        add(ti, 0, ("meta", 0x58, bytes([rng.randint(1, 12), rng.randint(0, 5), 24, 8])))  # time signature
    if rng.random() < 0.3:
        add(ti, tick(), ("meta", 0x59, bytes([rng.randint(-7, 7) & 0xFF, rng.randint(0, 1)])))  # key signature
    if rng.random() < 0.15:
        add(ti, tick(), ("meta", 0x7F, bytes(rng.randrange(256) for _ in range(rng.randint(0, 10)))))
    if rng.random() < 0.15:  # unknown meta type
        payload = bytes(rng.randrange(256) for _ in range(rng.randint(0, 10)))
        add(ti, tick(), ("meta", rng.choice(UNKNOWN_META), payload))
    if rng.random() < 0.1:  # system common messages that leak into files
        add(ti, tick(), rng.choice([
            ("songpos", rng.randrange(16384)),
            ("song_select", rng.randrange(128)),
            ("quarter_frame", rng.randrange(8), rng.randrange(16)),
        ]))
    if rng.random() < 0.08:  # a long gap: 4-byte delta times
        far = length + rng.randint(2 ** 21, 2 ** 23)
        ch, pitch = rng.choice(chans), rng.choice(pitches)
        add(ti, far, ("note_on", ch, pitch, 99))
        add(ti, far + rng.randint(0, beat), ("note_off", ch, pitch, 0))


def note_offs_as_note_on0(song, rng):
    """Turn most note-offs into note-on velocity 0, as many real files do."""
    tracks = [
        [(t, ("note_on", m[1], m[2], 0)) if m[0] == "note_off" and rng.random() < 0.7 else (t, m) for t, m in trk]
        for trk in song.tracks
    ]
    return replace(song, tracks=tracks)


def drop_some_eots(song, rng):
    """Omit End-of-Track in some tracks: both readers then read to the chunk end."""
    return replace(song, eot=[rng.random() < 0.7 for _ in song.tracks])


# --------------------------------------------------------------------------
# Writers
# --------------------------------------------------------------------------


def vlq(value, extra=0):
    """Variable-length quantity; *extra* adds redundant leading 0x80 bytes (max 4 bytes in all)."""
    out = [value & 0x7F]
    value >>= 7
    while value:
        out.append(0x80 | (value & 0x7F))
        value >>= 7
    out.extend([0x80] * max(0, min(extra, 4 - len(out))))
    return bytes(reversed(out))


def channel_bytes(msg):
    status = CHANNEL_STATUS[msg[0]] | msg[1]
    if msg[0] == "pitchwheel":
        value = msg[2] + 8192
        return status, bytes([value & 0x7F, value >> 7])
    if msg[0] in ("program_change", "aftertouch"):
        return status, bytes([msg[2]])
    return status, bytes([msg[2], msg[3]])


def system_bytes(msg):
    if msg[0] == "songpos":
        return bytes([0xF2, msg[1] & 0x7F, msg[1] >> 7])
    if msg[0] == "song_select":
        return bytes([0xF3, msg[1]])
    return bytes([0xF1, (msg[1] << 4) | msg[2]])  # quarter frame


def encode_track(events, end_tick, rng, *, running="aggressive", write_eot=True, pad_vlq=False,
                 escapes=False, stats=None):
    """Byte-level MTrk body writer.

    running: "never" writes every status byte, "simple" uses running status like
    mido (reset by meta events), "aggressive" keeps it across meta events too.
    SysEx and system-common messages always reset it (mido's reader would let them
    set running status, which parse_midi intentionally does not).
    """
    def num(value):
        return vlq(value, rng.randint(1, 3) if pad_vlq and rng.random() < 0.3 else 0)

    body = bytearray()
    last, status, after_meta = 0, None, False
    for tick, msg in events:
        if escapes and rng.random() < 0.05:  # F7 "escape" packet; payload < 0x80 so mido accepts it
            body += num(0) + b"\xF7" + num(2) + bytes([rng.randrange(128), rng.randrange(128)])
            status = None
        body += num(tick - last)
        last = tick
        kind = msg[0]
        if kind in CHANNEL_STATUS:
            st, data = channel_bytes(msg)
            if running != "never" and st == status:
                if stats is not None and after_meta:
                    stats["running status across meta"] += 1
            else:
                body.append(st)
            body += data
            status, after_meta = st, False
        elif kind == "meta":
            body += bytes([0xFF, msg[1]]) + num(len(msg[2])) + msg[2]
            if running != "aggressive":
                status = None
            after_meta = True
        elif kind == "sysex":
            payload = bytes(msg[1]) + b"\xF7"
            body += b"\xF0" + num(len(payload)) + payload
            status = None
        else:
            body += system_bytes(msg)
            status = None
    if write_eot:
        body += num(end_tick - last) + b"\xFF\x2F\x00"
    return bytes(body)


def chunk(cid, payload):
    return cid + struct.pack(">I", len(payload)) + payload


def encode_file(fmt, division, bodies, header_extra=b""):
    header = chunk(b"MThd", struct.pack(">HHH", fmt, len(bodies), division) + header_extra)
    return header + b"".join(chunk(b"MTrk", body) for body in bodies)


def encode_song(song, rng, *, running=None, aggressive=False, stats=None):
    running = running or ("aggressive" if aggressive else rng.choice(["never", "simple", "aggressive"]))
    bodies = [
        encode_track(events, end, rng, running=running, write_eot=eot, pad_vlq=aggressive,
                     escapes=aggressive, stats=stats)
        for events, end, eot in zip(song.tracks, song.ends, song.eot)
    ]
    extra = bytes(rng.randrange(256) for _ in range(rng.randint(1, 4))) if aggressive and rng.random() < 0.3 else b""
    return encode_file(song.fmt, song.division, bodies, extra)


def to_mido_msg(msg, delta):
    kind = msg[0]
    if kind == "meta":
        meta = build_meta_message(msg[1], list(msg[2]), delta)
        meta.time = delta  # build_meta_message drops it for unknown types
        return meta
    if kind == "sysex":
        return mido.Message("sysex", data=msg[1], time=delta)
    if kind == "songpos":
        return mido.Message("songpos", pos=msg[1], time=delta)
    if kind == "song_select":
        return mido.Message("song_select", song=msg[1], time=delta)
    if kind == "quarter_frame":
        return mido.Message("quarter_frame", frame_type=msg[1], frame_value=msg[2], time=delta)
    ch = msg[1]
    if kind in ("note_on", "note_off"):
        return mido.Message(kind, channel=ch, note=msg[2], velocity=msg[3], time=delta)
    if kind == "polytouch":
        return mido.Message(kind, channel=ch, note=msg[2], value=msg[3], time=delta)
    if kind == "control_change":
        return mido.Message(kind, channel=ch, control=msg[2], value=msg[3], time=delta)
    if kind == "program_change":
        return mido.Message(kind, channel=ch, program=msg[2], time=delta)
    if kind == "aftertouch":
        return mido.Message(kind, channel=ch, value=msg[2], time=delta)
    return mido.Message("pitchwheel", channel=ch, pitch=msg[2], time=delta)


def to_mido_bytes(song):
    mf = mido.MidiFile(type=song.fmt, ticks_per_beat=song.division)
    for events, end in zip(song.tracks, song.ends):
        track, last = mido.MidiTrack(), 0
        for tick, msg in events:
            track.append(to_mido_msg(msg, tick - last))
            last = tick
        track.append(mido.MetaMessage("end_of_track", time=end - last))
        mf.tracks.append(track)
    buf = io.BytesIO()
    mf.save(file=buf)
    return buf.getvalue()


# --------------------------------------------------------------------------
# Views: [(events, end_tick)] per track, events reduced to what parse_midi uses
# --------------------------------------------------------------------------


def _norm(msg):
    kind = msg[0]
    if kind == "note_on":
        return ("on", msg[1], msg[2], msg[3]) if msg[3] > 0 else ("off", msg[1], msg[2])
    if kind == "note_off":
        return ("off", msg[1], msg[2])
    if kind == "program_change":
        return ("program", msg[1], msg[2])
    if kind == "meta" and msg[1] == 0x51:
        return ("tempo", int.from_bytes(msg[2], "big"))
    if kind == "meta" and msg[1] == 0x03:
        return ("name", msg[2].decode("latin-1"))
    return None


def neutral_view(song):
    view = []
    for events, end, eot in zip(song.tracks, song.ends, song.eot):
        evs = [(tick, n) for tick, msg in events if (n := _norm(msg)) is not None]
        view.append((evs, end if eot else (events[-1][0] if events else 0)))
    return view


def _norm_mido(m):
    if m.type == "note_on":
        return ("on", m.channel, m.note, m.velocity) if m.velocity > 0 else ("off", m.channel, m.note)
    if m.type == "note_off":
        return ("off", m.channel, m.note)
    if m.type == "program_change":
        return ("program", m.channel, m.program)
    if m.type == "set_tempo":
        return ("tempo", m.tempo)
    if m.type == "track_name":
        return ("name", m.name)
    return None


def mido_view(data):
    mf = mido.MidiFile(file=io.BytesIO(data))
    view = []
    for track in mf.tracks:
        tick, evs = 0, []
        for m in track:
            tick += m.time
            if m.type == "end_of_track":
                break
            if (n := _norm_mido(m)) is not None:
                evs.append((tick, n))
        view.append((evs, tick))
    return mf, view


# --------------------------------------------------------------------------
# The model: what parse_midi should return
# --------------------------------------------------------------------------


class TempoModel:
    """Exact tick -> seconds for [(tick, usec_per_quarter)] in effective order (last per tick wins)."""

    def __init__(self, changes, tpb):
        self.tpb = tpb
        self.points = [(0, Fraction(0), DEFAULT_TEMPO)]
        for tick, tempo in changes:
            t0, s0, q0 = self.points[-1]
            if tick == t0:
                self.points[-1] = (t0, s0, tempo)
            else:
                self.points.append((tick, s0 + Fraction((tick - t0) * q0, 1_000_000 * tpb), tempo))
        self.ticks = [p[0] for p in self.points]

    def __call__(self, tick):
        t0, s0, q0 = self.points[bisect.bisect_right(self.ticks, tick) - 1]
        return s0 + Fraction((tick - t0) * q0, 1_000_000 * self.tpb)


@dataclass
class ExpectedTrack:
    name: str
    channels: set
    programs: dict
    notes: list
    end_tick: int


class Model:
    def __init__(self, fmt, division, view):
        self.fmt, self.division = fmt, division
        tempos = sorted(
            (tick, ti, j, ev[1])
            for ti, (evs, _end) in enumerate(view)
            for j, (tick, ev) in enumerate(evs)
            if ev[0] == "tempo"
        )
        self.tempo_changes = [(tick, tempo) for tick, _ti, _j, tempo in tempos]
        if division & 0x8000:
            code, tpf = 256 - (division >> 8), division & 0xFF
            fps = Fraction(2997, 100) if code == 29 else Fraction(code)
            self.smpte, self.ticks_per_beat = (float(fps), tpf), None
            fns = [lambda tick, rate=fps * tpf: Fraction(tick) / rate] * len(view)
        else:
            self.smpte, self.ticks_per_beat = None, division
            if fmt == 2:
                fns = [TempoModel([(t, q) for t, ti2, _j, q in tempos if ti2 == ti], division)
                       for ti in range(len(view))]
            else:
                fns = [TempoModel(self.tempo_changes, division)] * len(view)
        self.seconds = fns
        self.tracks = [self._track(ti, evs, end, fn) for ti, ((evs, end), fn) in enumerate(zip(view, fns))]
        self.duration = max((float(fn(end)) for (_evs, end), fn in zip(view, fns)), default=0.0)
        tempo0 = DEFAULT_TEMPO
        for tick, tempo in self.tempo_changes:
            if tick == 0:
                tempo0 = tempo
        self.initial_bpm = 60_000_000.0 / tempo0

    @staticmethod
    def _track(ti, evs, end, sec):
        name, channels, programs = None, set(), {}
        open_notes, pairs = {}, []
        for tick, ev in evs:
            if ev[0] == "on":
                open_notes.setdefault((ev[1], ev[2]), deque()).append((tick, ev[3]))
                channels.add(ev[1])
            elif ev[0] == "off":
                queue = open_notes.get((ev[1], ev[2]))
                if queue:  # FIFO: the oldest sounding note of that channel and pitch ends
                    start, vel = queue.popleft()
                    pairs.append((start, tick, ev[2], vel, ev[1]))
            elif ev[0] == "program":
                programs.setdefault(ev[1], ev[2])
            elif ev[0] == "name" and name is None:
                name = ev[1]
        for (ch, pitch), queue in open_notes.items():
            pairs.extend((start, end, pitch, vel, ch) for start, vel in queue)
        notes = [Note(float(sec(s)), float(sec(e)), p, v, ch, ti) for s, e, p, v, ch in pairs]
        return ExpectedTrack(name or "", channels, programs, notes, end)


def check_model_against_mido_playback(mf, model):
    """Validate the oracle itself: mido's playback clock must agree with the tempo model."""
    seconds = model.seconds[0]
    tick, secs = 0, 0.0
    for raw, timed in zip(mf.merged_track, mf):
        tick += raw.time
        secs += timed.time
        expected = float(seconds(tick))
        assert abs(expected - secs) <= TOL + 1e-10 * expected, (tick, expected, secs)


def _note_key(n):
    return (n.start, n.pitch, n.channel, n.velocity, n.end)


def assert_same_notes(got, expected, where):
    got, expected = sorted(got, key=_note_key), sorted(expected, key=_note_key)
    assert len(got) == len(expected), f"{where}: {len(got)} notes, expected {len(expected)}"
    for a, b in zip(got, expected):
        ok = ((a.pitch, a.velocity, a.channel, a.track) == (b.pitch, b.velocity, b.channel, b.track)
              and abs(a.start - b.start) <= TOL and abs(a.end - b.end) <= TOL)
        assert ok, f"{where}: got {a}, expected {b}"


def assert_matches(data, model, where):
    assert data.format == model.fmt, where
    assert data.ticks_per_beat == model.ticks_per_beat, where
    assert data.smpte == model.smpte, where
    assert len(data.tracks) == len(model.tracks), where
    for ti, (got, exp) in enumerate(zip(data.tracks, model.tracks)):
        w = f"{where}, track {ti}"
        assert got.index == ti, w
        assert got.end_tick == exp.end_tick, w
        assert got.name == exp.name, w
        assert got.channels == exp.channels, w
        assert got.programs == exp.programs, w
        assert_same_notes(got.notes, exp.notes, w)
        keys = [(n.start, n.pitch) for n in got.notes]
        assert keys == sorted(keys), f"{w}: Track.notes not sorted by (start, pitch)"
    assert data.tempo_changes == model.tempo_changes, where
    assert abs(data.duration - model.duration) <= TOL, (where, data.duration, model.duration)
    assert abs(data.initial_bpm - model.initial_bpm) <= 1e-9 * model.initial_bpm, where
    every = data.all_notes()
    assert data.note_count == len(every) == sum(len(t.notes) for t in model.tracks), where
    keys = [(n.start, n.pitch, n.track) for n in every]
    assert keys == sorted(keys), f"{where}: all_notes() not sorted by (start, pitch, track)"
    assert_same_notes(every, [n for t in model.tracks for n in t.notes], where)


# --------------------------------------------------------------------------
# a/b. Files written by mido, compared with mido reading the same bytes
# --------------------------------------------------------------------------


@needs_mido
@pytest.mark.parametrize("seed", range(320))
def test_mido_written_files_match_mido(seed):
    rng = random.Random(seed)
    song = gen_song(rng, fmt=rng.choice((0, 1)))
    data = to_mido_bytes(song)
    mf, view = mido_view(data)
    assert view == neutral_view(song)  # oracle self-check: mido decodes what was generated
    model = Model(song.fmt, song.division, view)
    check_model_against_mido_playback(mf, model)
    assert_matches(parse_midi(data), model, f"seed {seed}")


# --------------------------------------------------------------------------
# c. Aggressive running status from a byte-level writer
# --------------------------------------------------------------------------


@needs_mido
@pytest.mark.parametrize("seed", range(160))
def test_running_status_files_match_mido(seed):
    rng = random.Random(10_000 + seed)
    song = drop_some_eots(note_offs_as_note_on0(gen_song(rng, fmt=rng.choice((0, 1))), rng), rng)
    data = encode_song(song, rng, aggressive=True)
    mf, view = mido_view(data)
    assert view == neutral_view(song)
    model = Model(song.fmt, song.division, view)
    check_model_against_mido_playback(mf, model)
    assert_matches(parse_midi(data), model, f"seed {seed}")


def test_running_status_writer_really_uses_running_status_across_meta():
    rng = random.Random(1)
    stats = Counter()
    for _ in range(40):
        encode_song(note_offs_as_note_on0(gen_song(rng, fmt=1), rng), rng, aggressive=True, stats=stats)
    assert stats["running status across meta"] > 20


def test_unknown_meta_events_keep_their_delta_time():
    # mido 1.3.3 gets this wrong (reads the meta's delta as 0), so it is checked by hand here.
    body = b"\x00\x90\x3C\x64" + b"\x64\xFF\x60\x01\x00" + b"\x00\x80\x3C\x00" + b"\x00\xFF\x2F\x00"
    data = parse_midi(encode_file(0, 96, [body]))
    assert [(n.start, n.end) for n in data.all_notes()] == [(0.0, 100 * 0.5 / 96)]
    assert data.tracks[0].end_tick == 100


def test_zero_tempo_is_ignored():
    # mido would stop the clock (and initial_bpm would divide by zero); parse_midi skips it.
    body = b"\x00\xFF\x51\x03\x00\x00\x00" + b"\x83\x60\x90\x3C\x64" + b"\x83\x60\x80\x3C\x00" + b"\x00\xFF\x2F\x00"
    data = parse_midi(encode_file(0, 480, [body]))
    assert data.tempo_changes == [] and data.initial_bpm == 120.0
    assert [(n.start, n.end) for n in data.all_notes()] == [(0.5, 1.0)]


def test_running_status_across_meta_and_non_minimal_vlqs():
    # 90 3C 64 | FF 01 'ab' | 3E 64 (running status after a meta) | 3C 00 3E 00 (note-on vel 0)
    body = (
        b"\x00\x90\x3C\x64" + b"\x80\x00\xFF\x01\x02ab" + b"\x80\x80\x00\x3E\x64"
        + b"\x83\x60\x3C\x00" + b"\x00\x3E\x00" + b"\x00\xFF\x2F\x00"
    )
    data = encode_file(0, 480, [body])
    got = [(n.pitch, n.start, n.end) for n in parse_midi(data).all_notes()]
    assert got == [(60, 0.0, 0.5), (62, 0.0, 0.5)]
    if mido is not None:
        _, view = mido_view(data)
        assert Model(0, 480, view).tracks[0].notes == parse_midi(data).tracks[0].notes


# --------------------------------------------------------------------------
# d. SMPTE division (absolute time, tempo events must be ignored)
# --------------------------------------------------------------------------


@pytest.mark.parametrize("tpf", [1, 4, 8, 10, 40, 80, 100, 255])
@pytest.mark.parametrize("fps", [24, 25, 29, 30])
def test_smpte_division(fps, tpf):
    rng = random.Random(fps * 1000 + tpf)
    division = ((256 - fps) << 8) | tpf
    for i in range(3):
        song = drop_some_eots(gen_song(rng, fmt=rng.choice((0, 1, 2)), division=division), rng)
        data = encode_song(song, rng)
        model = Model(song.fmt, division, neutral_view(song))
        parsed = parse_midi(data)
        assert parsed.smpte == (29.97 if fps == 29 else float(fps), tpf)
        assert parsed.ticks_per_beat is None
        assert_matches(parsed, model, f"fps {fps}, tpf {tpf}, song {i}")
        for trk, (evs, _end) in zip(parsed.tracks, neutral_view(song)):
            starts = sorted({tick for tick, ev in evs if ev[0] == "on"})
            got = sorted({n.start for n in trk.notes})
            assert len(got) == len(starts)
            for tick, start in zip(starts, got):
                assert abs(start - tick / ((29.97 if fps == 29 else fps) * tpf)) <= TOL
        if mido is not None:
            assert mido_view(data)[1] == neutral_view(song)


@pytest.mark.parametrize("code", [1, 23, 26, 28, 31, 60, 127, 128])
def test_invalid_smpte_rate_raises(code):
    body = b"\x00\x90\x3C\x64\x10\x80\x3C\x00\x00\xFF\x2F\x00"
    with pytest.raises(MidiError):
        parse_midi(encode_file(0, ((256 - code) << 8) | 40, [body]))


def test_smpte_zero_ticks_per_frame_raises():
    with pytest.raises(MidiError):
        parse_midi(encode_file(0, (256 - 25) << 8, [b"\x00\xFF\x2F\x00"]))


# --------------------------------------------------------------------------
# Format 2: every track has its own tempo map (model only, not mido's timing)
# --------------------------------------------------------------------------


@pytest.mark.parametrize("seed", range(60))
def test_format2_tracks_use_their_own_tempo_map(seed):
    rng = random.Random(20_000 + seed)
    song = gen_song(rng, fmt=2)
    if mido is not None and seed % 2:
        data = to_mido_bytes(song)
    else:
        song = drop_some_eots(song, rng)
        data = encode_song(song, rng)
    if mido is not None:
        assert mido_view(data)[1] == neutral_view(song)
    assert_matches(parse_midi(data), Model(2, song.division, neutral_view(song)), f"seed {seed}")


# --------------------------------------------------------------------------
# write_midi output: mido agrees with parse_midi, and notes round-trip
# --------------------------------------------------------------------------


@pytest.mark.parametrize("seed", range(25))
def test_write_midi_round_trips_and_matches_mido(seed):
    rng = random.Random(70_000 + seed)
    tpb, tempo = rng.choice([24, 96, 480, 960]), rng.randint(250_000, 1_500_000)
    tick_s = tempo / 1e6 / tpb
    notes, expected = [], []
    track_ids = sorted(rng.sample(range(8), rng.randint(1, 4)))
    for rank, track in enumerate(track_ids):
        for ch in rng.sample(range(16), rng.randint(1, 2)):
            for pitch in rng.sample(range(128), rng.randint(1, 4)):
                t = rng.randint(0, 50)
                for _ in range(rng.randint(1, 6)):  # no overlaps per key, so pairing is unambiguous
                    start, end = t, t + rng.randint(0, 3 * tpb)
                    vel = rng.randint(1, 127)
                    jitter = rng.uniform(-0.4, 0.4) * tick_s  # off-grid times round to the nearest tick
                    notes.append(Note(max(0.0, start * tick_s + jitter), end * tick_s + jitter, pitch, vel, ch, track))
                    expected.append(Note(start * tick_s, max(end, start + 1) * tick_s, pitch, vel, ch, rank + 1))
                    t = max(end, start + 1) + rng.randint(0, tpb)
    rng.shuffle(notes)
    names = {track: f"Track {track}" for track in track_ids if rng.random() < 0.5}
    data = midi.write_midi(notes, ticks_per_beat=tpb, tempo=tempo, track_names=names)
    parsed = parse_midi(data)
    assert_same_notes(parsed.all_notes(), expected, f"seed {seed}")
    assert [t.name for t in parsed.tracks] == [""] + [names.get(track, "") for track in track_ids]
    if mido is not None:
        mf, view = mido_view(data)
        model = Model(1, tpb, view)
        check_model_against_mido_playback(mf, model)
        assert_matches(parsed, model, f"seed {seed}")


# --------------------------------------------------------------------------
# Containers: alien chunks, longer MThd, junk before MThd, RIFF-RMID, read_midi
# --------------------------------------------------------------------------


@pytest.mark.parametrize("seed", range(30))
def test_container_variants_parse_identically(seed, tmp_path):
    rng = random.Random(60_000 + seed)
    song = gen_song(rng, fmt=rng.choice((0, 1, 2)))
    bodies = [encode_track(events, end, rng) for events, end in zip(song.tracks, song.ends)]
    plain = encode_file(song.fmt, song.division, bodies)
    expected = parse_midi(plain)

    def alien():
        return chunk(rng.choice([b"XFIH", b"XFKM", b"MTrX", b"\x00\x00\x00\x00"]),
                     bytes(rng.randrange(256) for _ in range(rng.randint(0, 9))))

    header = chunk(b"MThd", struct.pack(">HHH", song.fmt, len(bodies), song.division))
    with_aliens = header + alien() + b"".join(chunk(b"MTrk", body) + alien() for body in bodies)
    longer_header = encode_file(song.fmt, song.division, bodies, header_extra=b"\x00\x01\x02")
    junk = bytes(rng.randrange(256) for _ in range(rng.randint(1, 1000))).replace(b"MThd", b"")

    def riff_chunk(cid, payload):  # little-endian size, padded to an even length
        return cid + struct.pack("<I", len(payload)) + payload + b"\x00" * (len(payload) & 1)

    riff_payload = b"RMID" + riff_chunk(b"LIST", b"odd") + riff_chunk(b"data", plain)
    riff = b"RIFF" + struct.pack("<I", len(riff_payload)) + riff_payload
    path = tmp_path / "song.mid"
    path.write_bytes(plain)
    for label, data in [("aliens", with_aliens), ("longer MThd", longer_header), ("junk", junk + plain),
                        ("RIFF", riff), ("bytearray", bytearray(plain))]:
        assert parse_midi(data) == expected, label
    assert midi.read_midi(str(path)) == expected


# --------------------------------------------------------------------------
# e. Robustness: mutated files parse or raise MidiError, quickly
# --------------------------------------------------------------------------


@contextmanager
def deadline(seconds):
    """Turn a hang into a test failure (where SIGALRM is available)."""
    if not hasattr(signal, "setitimer") or threading.current_thread() is not threading.main_thread():
        yield
        return

    def expired(signum, frame):
        raise TimeoutError(f"still running after {seconds} s")

    previous = signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def check_sane(data, blob):
    assert isinstance(data, MidiData)
    assert data.format in (0, 1, 2)
    assert math.isfinite(data.duration) and data.duration >= 0
    limit = data.duration * (1 + 1e-12) + 1e-9
    for i, trk in enumerate(data.tracks):
        assert trk.index == i
        for n in trk.notes:
            assert n.track == i and 0 <= n.pitch <= 127 and 1 <= n.velocity <= 127 and 0 <= n.channel <= 15, blob.hex()
            assert 0 <= n.start <= n.end <= limit, (n, data.duration, blob.hex())
        trk.label()
    assert len(data.all_notes()) == data.note_count
    assert math.isfinite(data.initial_bpm) and data.initial_bpm > 0


def check_parse_is_safe(blob):
    t0 = time.perf_counter()
    try:
        data = parse_midi(blob)
    except MidiError:
        data = None
    except Exception as exc:  # anything but MidiError is a bug
        pytest.fail(f"parse_midi raised {type(exc).__name__}: {exc}\ninput: {blob.hex()}")
    elapsed = time.perf_counter() - t0
    assert elapsed < 1.0, f"parse_midi took {elapsed:.2f} s on {len(blob)} bytes"
    if data is not None:
        check_sane(data, blob)
    return data


INTERESTING = [0x00, 0x01, 0x7F, 0x80, 0x81, 0x2F, 0x51, 0x03, 0xF0, 0xF2, 0xF7, 0xF8, 0xFF]
HUGE_VLQS = [b"\xff\xff\xff\x7f", b"\x8f\xff\xff\xff\x7f", b"\x81\x80\x80\x00", b"\xff\xff\xff\xff"]


def mutate(rng, data):
    b = bytearray(data)
    for _ in range(rng.randint(1, 3)):
        n = len(b)
        if n == 0:
            b.append(rng.randrange(256))
            continue
        op = rng.randrange(10)
        if op == 0:  # overwrite bytes
            for _ in range(rng.randint(1, 4)):
                b[rng.randrange(n)] = rng.randrange(256)
        elif op == 1:  # flip a bit
            b[rng.randrange(n)] ^= 1 << rng.randrange(8)
        elif op == 2:  # truncate
            del b[rng.randrange(n):]
        elif op == 3:  # insert junk
            i = rng.randrange(n + 1)
            b[i:i] = bytes(rng.randrange(256) for _ in range(rng.randint(1, 16)))
        elif op == 4:  # delete a range
            i = rng.randrange(n)
            del b[i:i + rng.randint(1, 16)]
        elif op == 5:  # duplicate a range
            i, j = rng.randrange(n), rng.randrange(n + 1)
            b[j:j] = b[i:i + rng.randint(1, 32)]
        elif op == 6:  # huge or over-long variable-length quantity
            i = rng.randrange(n + 1)
            b[i:i] = rng.choice(HUGE_VLQS)
        elif op == 7:  # an interesting byte
            b[rng.randrange(n)] = rng.choice(INTERESTING)
        elif op == 8:  # a chunk length
            fields = [m.start() + 4 for m in re.finditer(b"MTrk|MThd", bytes(b)) if m.start() + 8 <= n]
            if fields:
                i = rng.choice(fields)
                old = struct.unpack(">I", b[i:i + 4])[0]
                new = rng.choice([0, 1, 5, 6, old - 1, old + 1, old + 1000, 0x7FFFFFFF, 0xFFFFFFFF,
                                  rng.randrange(2 ** 32)])
                b[i:i + 4] = struct.pack(">I", new % 2 ** 32)
        else:  # a header word: format, track count or division
            if n >= 14:
                i = rng.choice([8, 10, 12])
                word = rng.choice([0, 1, 2, 3, 0x7FFF, 0x8000, 0xE728, 0xE300, 0xFFFF, rng.randrange(65536)])
                b[i:i + 2] = struct.pack(">H", word)
    if rng.random() < 0.05:  # RIFF-RMID wrapper with possibly wrong sizes
        size = len(b) + rng.choice([0, 0, 1, -3, 1000])
        inner = b"RMID" + b"data" + struct.pack("<I", max(0, size)) + bytes(b)
        b = bytearray(b"RIFF" + struct.pack("<I", len(inner)) + inner)
    return bytes(b)


def small_valid_file(rng):
    song = gen_song(rng, fmt=rng.choice((0, 1, 2)), small=True)
    if rng.random() < 0.3:
        song = replace(song, division=((256 - rng.choice([24, 25, 29, 30])) << 8) | rng.randint(1, 100))
    song = drop_some_eots(note_offs_as_note_on0(song, rng), rng)
    return encode_song(song, rng, aggressive=rng.random() < 0.5)


@pytest.mark.parametrize("seed", range(40))
def test_mutated_files_parse_or_raise_midierror(seed):
    rng = random.Random(30_000 + seed)
    base = small_valid_file(rng)
    assert check_parse_is_safe(base) is not None
    with deadline(30):
        for _ in range(150):
            check_parse_is_safe(mutate(rng, base))


@pytest.mark.parametrize("seed", range(6))
def test_every_truncation_and_single_byte_change_is_safe(seed):
    rng = random.Random(40_000 + seed)
    base = small_valid_file(rng)
    with deadline(30):
        for cut in range(len(base) + 1):
            check_parse_is_safe(base[:cut])
        for i in range(len(base)):
            for value in (0x00, 0x7F, 0x80, 0xFF, rng.randrange(256)):
                b = bytearray(base)
                b[i] = value
                check_parse_is_safe(bytes(b))


def test_huge_lengths_do_not_hang_or_crash():
    note = b"\x00\x90\x3C\x64\x60\x80\x3C\x00"
    cases = [
        note + b"\x00\xFF\x01\xFF\xFF\xFF\x7F" + b"abc",  # meta length 0x0FFFFFFF
        note + b"\x00\xF0\xFF\xFF\xFF\x7F" + b"\x01\xF7",  # SysEx length 0x0FFFFFFF
        note + b"\x00\xF7\xFF\xFF\xFF\x7F",  # escape length 0x0FFFFFFF
        note + b"\x00\xFF\x01\xFF\xFF\xFF\xFF\x7F",  # 5-byte length
        b"\xFF\xFF\xFF\xFF\x7F" + note,  # 5-byte delta
        b"\x8F\xFF\xFF\x7F\x90\x3C\x64" + b"\x8F\xFF\xFF\x7F\x80\x3C\x00",  # maximal deltas
    ]
    with deadline(10):
        for body in cases:
            check_parse_is_safe(encode_file(0, 96, [body]))
        data = encode_file(1, 96, [note + b"\x00\xFF\x2F\x00"] * 2)
        for size in (0, 0x7FFFFFFF, 0xFFFFFFFF):
            check_parse_is_safe(data[:18] + struct.pack(">I", size) + data[22:])  # first MTrk length
            check_parse_is_safe(data[:4] + struct.pack(">I", size) + data[8:])  # MThd length
            riff_body = b"RMID" + b"data" + struct.pack("<I", size) + data
            check_parse_is_safe(b"RIFF" + struct.pack("<I", size) + riff_body)
        many = encode_file(0, 96, [b"\x00\x90\x3C\x64" + b"\x00\x3C\x64" * 3000 + b"\x00\x3C\x00" * 3000])
        assert check_parse_is_safe(many).note_count == 3001


# --------------------------------------------------------------------------
# Regressions for bugs this file found (fixed in midi.py)
# --------------------------------------------------------------------------


def _track_file(*bodies):
    return encode_file(1 if len(bodies) > 1 else 0, 480, list(bodies))


NOTE_60 = b"\x00\x90\x3C\x64" + b"\x83\x60\x80\x3C\x00"  # note 60 from tick 0 to 480 (2-byte delta)
EOT = b"\x00\xFF\x2F\x00"
NEXT_NOTE = b"\x83\x60\x90\x3E\x64" + EOT  # note-on 62 after a 2-byte delta
LONG_TEXT = b"\x00\xFF\x01\x81\x00" + b"x" * 128 + EOT  # text meta with a 2-byte length
LONG_SYSEX = b"\x00\xF0\x81\x00" + b"\x01" * 127 + b"\xF7" + EOT  # SysEx with a 2-byte length


@pytest.mark.parametrize("rest, keep", [
    (EOT, 3),  # the file lost only its last byte: ... 00 FF 2F
    (NEXT_NOTE, 1),  # cut inside a 2-byte delta time
    (LONG_TEXT, 3),  # cut after FF 01, before the meta length
    (LONG_TEXT, 4),  # cut inside the meta length
    (LONG_SYSEX, 2),  # cut after F0, before the SysEx length
    (LONG_SYSEX, 3),  # cut inside the SysEx length
], ids=["eot-last-byte-missing", "delta", "meta-length-missing", "meta-length-partial",
        "sysex-length-missing", "sysex-length-partial"])
def test_truncated_final_chunk_inside_a_vlq_is_tolerated(rest, keep):
    full = _track_file(NOTE_60 + rest)
    data = full[:14 + 8 + len(NOTE_60) + keep]  # the file stops mid-event; MTrk length says more follows
    notes = parse_midi(data).all_notes()
    assert [(n.pitch, n.start, n.end) for n in notes] == [(60, 0.0, 0.5)]


def test_meta_payload_does_not_read_past_its_chunk():
    # Track 1's chunk ends one byte into a 3-byte tempo payload; the next bytes are b"MT" of track 2's
    # header, which parse_midi reads as part of the tempo (0x074D54 = 478548 us per quarter).
    conductor = b"\x00\xFF\x51\x03\x07"
    body = b"\x83\x60\x90\x3C\x64" + b"\x83\x60\x80\x3C\x00" + b"\x00\xFF\x2F\x00"
    data = parse_midi(_track_file(conductor, body))
    assert data.tempo_changes == []
    assert [(n.start, n.end) for n in data.all_notes()] == [(0.5, 1.0)]


def test_track_name_does_not_read_past_its_chunk():
    named = b"\x00\xFF\x03\x08" + b"Pia"  # 8-byte name, 3 bytes left in the chunk
    data = parse_midi(_track_file(named, NOTE_60 + EOT))
    assert data.tracks[0].name == "Pia"


@pytest.mark.parametrize("rest, keep", [
    (b"\x00\x90\x3E\x64" + EOT, 0), (b"\x00\x90\x3E\x64" + EOT, 1),
    (b"\x00\x90\x3E\x64" + EOT, 2), (b"\x00\x90\x3E\x64" + EOT, 3),
    (EOT, 1), (EOT, 2),
])
def test_truncated_final_chunk_between_or_inside_channel_events_is_tolerated(rest, keep):
    # The leniency that does work: a cut between events, inside a channel message or before a meta type.
    data = _track_file(NOTE_60 + rest)[:14 + 8 + len(NOTE_60) + keep]
    notes = parse_midi(data).all_notes()
    assert [(n.pitch, n.start, n.end) for n in notes] == [(60, 0.0, 0.5)]


# --------------------------------------------------------------------------
# f. select_notes properties
# --------------------------------------------------------------------------


def _notes_for_selection(rng):
    if rng.random() < 0.35:
        song = gen_song(rng, fmt=1)
        return parse_midi(encode_song(song, rng)).all_notes()
    pitches = rng.sample(range(128), rng.randint(1, 4)) + [0, 127]
    bases = [rng.uniform(0, 10) for _ in range(rng.randint(1, 8))]
    notes = []
    for _ in range(rng.randint(0, 80)):
        start = max(0.0, rng.choice(bases) + rng.choice(
            [0.0, 0.0, 1e-4, -1e-4, 5e-4, 1e-3, 2e-3, 0.01, rng.uniform(-0.05, 0.05)]))
        end = start + rng.choice([0.0, 0.001, rng.uniform(0, 2), -0.1])  # end < start must not break it
        pitch, vel, ch, track = rng.choice(pitches), rng.randint(1, 127), rng.choice([0, 1, 9]), rng.randrange(4)
        notes.append(Note(start, end, pitch, vel, ch, track))
    rng.shuffle(notes)
    return notes


def check_select_notes(notes, out, *, tracks, include_drums, start, end, transpose, speed, merge_window):
    keys = [(n.start, n.pitch) for n in out]
    assert keys == sorted(keys), "output not sorted by (start, pitch)"
    use_end = end is not None and end > start
    eligible = []  # (shifted start, shifted end, pitch, original note)
    for n in notes:
        if tracks is not None and n.track not in tracks:
            continue
        if not include_drums and n.channel == DRUM_CHANNEL:
            continue
        if n.start < start - 1e-9 or (use_end and n.start >= end):
            continue
        pitch = n.pitch + transpose
        if not 0 <= pitch <= 127:
            continue
        s = (n.start - start) / speed
        eligible.append((s, max(s, (n.end - start) / speed), pitch, n))
    by_pitch = {}
    for o in out:
        assert isinstance(o, Note) and 0 <= o.pitch <= 127
        assert o.end >= o.start
        if not include_drums:
            assert o.channel != DRUM_CHANNEL
        if tracks is not None:
            assert o.track in tracks
        by_pitch.setdefault(o.pitch, []).append(o)
    for pitch, same in by_pitch.items():
        for a, b in zip(same, same[1:]):
            assert b.start - a.start > merge_window, f"pitch {pitch} struck twice within the window: {a}, {b}"
    # Each eligible note is absorbed by the latest kept note of its pitch at or before it.
    absorbed = {id(o): [] for o in out}
    for s, e, pitch, n in eligible:
        same = by_pitch.get(pitch, [])
        i = bisect.bisect_right([o.start for o in same], s) - 1
        assert i >= 0 and s - same[i].start <= merge_window, f"{n} was dropped"
        absorbed[id(same[i])].append((s, e, n))
    for o in out:
        group = absorbed[id(o)]
        assert group, f"{o} does not come from any eligible input note"
        assert o.velocity == max(n.velocity for _s, _e, n in group)
        assert o.end == max(e for _s, e, _n in group)
        assert any(s == o.start and (n.channel, n.track) == (o.channel, o.track) for s, _e, n in group)


@pytest.mark.parametrize("seed", range(150))
def test_select_notes_properties(seed):
    rng = random.Random(50_000 + seed)
    notes = _notes_for_selection(rng)
    starts = [n.start for n in notes] or [1.0]
    params = dict(
        tracks=rng.choice([None, None, {0}, {1, 2}, set(range(6)), set()]),
        include_drums=rng.random() < 0.5,
        start=rng.choice([0.0, 0.0, 1.0, rng.uniform(0, 5), rng.choice(starts)]),  # incl. exactly on a note
        end=rng.choice([None, None, 0.0, rng.uniform(0, 12), rng.choice(starts)]),
        transpose=rng.choice([0, 0, rng.randint(-30, 30), 127, -127]),
        speed=rng.choice([1.0, 1.0, 0.5, 2.0, 0.37, 3.0]),
        merge_window=rng.choice([0.001, 0.0, 0.01, 0.05, 0.2]),
    )
    out = select_notes(list(notes), **params)
    check_select_notes(notes, out, **params)
    keys = [((n.start - params["start"]) / params["speed"], n.pitch, n.velocity) for n in notes]
    if len(set(keys)) == len(keys):  # no ties, so the result must not depend on the input order
        assert select_notes(reversed(notes), **params) == out


def test_select_notes_rejects_non_positive_speed():
    for speed in (0.0, -1.0):
        with pytest.raises(ValueError):
            select_notes([Note(0.0, 1.0, 60)], speed=speed)
