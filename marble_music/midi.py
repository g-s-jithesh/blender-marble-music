# SPDX-License-Identifier: GPL-3.0-or-later
"""Dependency-free Standard MIDI File (SMF) reader and writer.

Pure Python (no ``bpy``), so it runs and is unit-tested outside Blender.

Reading supports SMF format 0, 1 and 2, RIFF-RMID wrappers, running status,
SysEx and meta events, tempo maps (including tempo changes mid-song), SMPTE
time division, and pairing of note-on/note-off events into notes whose start
and end are absolute times in seconds.
"""

from __future__ import annotations

import bisect
from collections import deque
import struct
from dataclasses import dataclass, field, replace
from typing import Iterable, Optional, Sequence

DEFAULT_TEMPO = 500_000  # microseconds per quarter note (= 120 BPM)
MAX_FILE_BYTES = 64 * 1024 * 1024  # real MIDI files are kilobytes; refuse anything absurd
DRUM_CHANNEL = 9  # General MIDI percussion is channel 10 (zero-based 9)

__all__ = [
    "DEFAULT_TEMPO",
    "DRUM_CHANNEL",
    "MAX_FILE_BYTES",
    "MidiData",
    "MidiError",
    "Note",
    "Track",
    "parse_midi",
    "read_midi",
    "select_notes",
    "write_midi",
]


class MidiError(ValueError):
    """The data is not a readable Standard MIDI File."""


class _Truncated(MidiError):
    """The data ends inside a variable-length quantity."""


@dataclass(frozen=True)
class Note:
    """One played note. Times are in seconds from the start of the song."""

    start: float
    end: float
    pitch: int
    velocity: int = 100
    channel: int = 0
    track: int = 0

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass
class Track:
    index: int
    name: str = ""
    notes: list = field(default_factory=list)
    channels: set = field(default_factory=set)
    programs: dict = field(default_factory=dict)  # channel -> first program number
    end_tick: int = 0

    @property
    def is_drum(self) -> bool:
        """True when every note of the track is on the General MIDI drum channel."""
        return bool(self.channels) and self.channels <= {DRUM_CHANNEL}

    def label(self) -> str:
        name = self.name or f"Track {self.index + 1}"
        chans = ", ".join(str(c + 1) for c in sorted(self.channels)) or "-"
        return f"{name}  ({len(self.notes)} notes, ch {chans})"


@dataclass
class MidiData:
    format: int
    ticks_per_beat: Optional[int]  # None when the file uses SMPTE timing
    smpte: Optional[tuple]  # (frames_per_second, ticks_per_frame) or None
    tracks: list
    tempo_changes: list  # [(tick, microseconds_per_quarter)] sorted by tick, then track, then file order
    duration: float  # seconds until the last event of the longest track

    @property
    def note_count(self) -> int:
        return sum(len(t.notes) for t in self.tracks)

    @property
    def initial_bpm(self) -> float:
        tempo = DEFAULT_TEMPO
        for tick, value in sorted(self.tempo_changes, key=lambda c: c[0]):
            if tick > 0:
                break
            tempo = value
        return 60_000_000.0 / tempo

    def all_notes(self) -> list:
        notes = [n for t in self.tracks for n in t.notes]
        notes.sort(key=lambda n: (n.start, n.pitch, n.track))
        return notes


# --------------------------------------------------------------------------
# Reading
# --------------------------------------------------------------------------


def read_midi(path: str) -> MidiData:
    """Read a ``.mid`` / ``.midi`` / ``.rmi`` file from disk."""
    with open(path, "rb") as fh:
        data = fh.read(MAX_FILE_BYTES + 1)
    return parse_midi(data)


def _read_vlq(data: bytes, pos: int, end: int) -> tuple:
    """Read a variable-length quantity (at most 4 bytes, per the SMF spec)."""
    value = 0
    for _ in range(4):
        if pos >= end:
            raise _Truncated("truncated variable-length quantity")
        byte = data[pos]
        pos += 1
        value = (value << 7) | (byte & 0x7F)
        if not byte & 0x80:
            return value, pos
    raise MidiError("variable-length quantity longer than 4 bytes")


def _unwrap_riff(data: bytes) -> bytes:
    """Return the SMF payload of a RIFF-RMID file, or *data* unchanged."""
    if data[:4] != b"RIFF" or data[8:12] != b"RMID":
        return data
    pos, n = 12, len(data)
    while pos + 8 <= n:
        cid = data[pos:pos + 4]
        size = struct.unpack("<I", data[pos + 4:pos + 8])[0]
        if cid == b"data":
            return data[pos + 8:pos + 8 + size]
        pos += 8 + size + (size & 1)  # RIFF chunks are word aligned
    raise MidiError("RIFF file has no MIDI data chunk")


def _decode_text(raw: bytes) -> str:
    raw = raw.replace(b"\x00", b"")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        text = raw.decode("latin-1")
    return text.strip()


# Data bytes that follow each channel-message status nibble.
_CHANNEL_DATA_LEN = {0x80: 2, 0x90: 2, 0xA0: 2, 0xB0: 2, 0xC0: 1, 0xD0: 1, 0xE0: 2}
# System common / real-time bytes that sometimes leak into files.
_SYSTEM_DATA_LEN = {0xF1: 1, 0xF2: 2, 0xF3: 1, 0xF6: 0, 0xF8: 0, 0xFA: 0, 0xFB: 0, 0xFC: 0, 0xFE: 0}


def _parse_track(data: bytes, start: int, end: int, index: int):
    """Parse one MTrk chunk into (Track-without-notes, channel events, tempo events)."""
    track = Track(index=index)
    events = []  # (tick, order, kind, channel, data1, data2)
    tempos = []  # (tick, order, microseconds_per_quarter)
    pos, tick, status, order = start, 0, None, 0

    while pos < end:
        try:
            delta, pos = _read_vlq(data, pos, end)
        except _Truncated:
            break
        tick += delta
        if pos >= end:
            break
        byte = data[pos]

        if byte == 0xFF:  # meta event
            if pos + 1 >= end:
                break
            meta_type = data[pos + 1]
            try:
                length, pos = _read_vlq(data, pos + 2, end)
            except _Truncated:
                break
            payload = data[pos:min(pos + length, end)]
            pos += length
            if meta_type == 0x2F:  # end of track
                break
            if meta_type == 0x51 and len(payload) == 3:
                tempo = int.from_bytes(payload, "big")
                if tempo > 0:
                    tempos.append((tick, order, tempo))
                    order += 1
            elif meta_type == 0x03 and not track.name:
                track.name = _decode_text(payload)
            continue

        if byte in (0xF0, 0xF7):  # SysEx (normal or escaped)
            try:
                length, pos = _read_vlq(data, pos + 1, end)
            except _Truncated:
                break
            pos += length
            continue

        if byte & 0x80:
            if byte >= 0xF0:  # stray system common / real-time message
                pos += 1 + _SYSTEM_DATA_LEN.get(byte, 0)
                continue
            status = byte
            pos += 1
        elif status is None:
            raise MidiError(f"track {index + 1}: data byte 0x{byte:02X} without a status byte")

        kind = status & 0xF0
        nbytes = _CHANNEL_DATA_LEN[kind]
        if pos + nbytes > end:
            break
        if any(b & 0x80 for b in data[pos:pos + nbytes]):
            raise MidiError(f"track {index + 1}: status byte where a data byte was expected (corrupt file)")
        d1 = data[pos]
        d2 = data[pos + 1] if nbytes == 2 else 0
        pos += nbytes
        events.append((tick, order, kind, status & 0x0F, d1, d2))
        order += 1

    track.end_tick = tick
    return track, events, tempos


class _TempoMap:
    """Converts ticks to seconds for a tempo map (or a fixed SMPTE rate)."""

    def __init__(self, tempos, ticks_per_beat=None, smpte=None):
        self.smpte_seconds_per_tick = None
        if smpte is not None:
            fps, tpf = smpte
            self.smpte_seconds_per_tick = 1.0 / (fps * tpf)
            return
        self.tpb = float(ticks_per_beat)
        self.ticks = [0]
        self.secs = [0.0]
        self.tempos = [DEFAULT_TEMPO]
        # *tempos* holds (tick, order, tempo). Sorting by (tick, order) keeps file
        # order for changes on the same tick, so the last one wins.
        for tick, _order, tempo in sorted(tempos, key=lambda t: (t[0], t[1])):
            if tick == self.ticks[-1]:
                self.tempos[-1] = tempo
                continue
            self.secs.append(self.secs[-1] + (tick - self.ticks[-1]) * self.tempos[-1] / (1e6 * self.tpb))
            self.ticks.append(tick)
            self.tempos.append(tempo)

    def seconds(self, tick: int) -> float:
        if self.smpte_seconds_per_tick is not None:
            return tick * self.smpte_seconds_per_tick
        i = bisect.bisect_right(self.ticks, tick) - 1
        return self.secs[i] + (tick - self.ticks[i]) * self.tempos[i] / (1e6 * self.tpb)


def _pair_notes(track: Track, events, tempo_map: _TempoMap) -> None:
    """Turn note-on/off events into Note objects (FIFO per channel and pitch)."""
    open_notes = {}  # (channel, pitch) -> [(start_tick, velocity), ...]
    notes = []
    for tick, _order, kind, channel, d1, d2 in sorted(events, key=lambda e: (e[0], e[1])):
        if kind == 0x90 and d2 > 0:
            open_notes.setdefault((channel, d1), deque()).append((tick, d2))
            track.channels.add(channel)
        elif kind == 0x80 or (kind == 0x90 and d2 == 0):
            stack = open_notes.get((channel, d1))
            if stack:
                start_tick, velocity = stack.popleft()
                notes.append((start_tick, tick, d1, velocity, channel))
        elif kind == 0xC0:
            track.programs.setdefault(channel, d1)
    # Notes still sounding when the track ends are closed at the end of the track.
    for (channel, pitch), stack in open_notes.items():
        for start_tick, velocity in stack:
            notes.append((start_tick, max(start_tick, track.end_tick), pitch, velocity, channel))

    seconds = tempo_map.seconds
    track.notes = sorted(
        (
            Note(seconds(s), seconds(e), pitch, velocity, channel, track.index)
            for s, e, pitch, velocity, channel in notes
        ),
        key=lambda n: (n.start, n.pitch),
    )


def parse_midi(data: bytes) -> MidiData:
    """Parse the bytes of a Standard MIDI File."""
    if len(data) > MAX_FILE_BYTES:
        raise MidiError(f"file is larger than {MAX_FILE_BYTES // (1024 * 1024)} MB; not a normal MIDI file")
    data = _unwrap_riff(bytes(data))
    head = data.find(b"MThd")
    if head < 0 or head > 4096:
        raise MidiError("not a MIDI file (no MThd header)")
    if head + 14 > len(data):
        raise MidiError("truncated MIDI header")
    header_len = struct.unpack(">I", data[head + 4:head + 8])[0]
    if header_len < 6:
        raise MidiError("invalid MIDI header length")
    fmt, ntracks, division = struct.unpack(">HHH", data[head + 8:head + 14])
    if fmt > 2:
        raise MidiError(f"unsupported MIDI format {fmt}")

    ticks_per_beat, smpte = None, None
    if division & 0x8000:
        fps = -struct.unpack("b", bytes([division >> 8]))[0]
        tpf = division & 0xFF
        if fps not in (24, 25, 29, 30) or tpf == 0:
            raise MidiError("invalid SMPTE time division")
        smpte = (29.97 if fps == 29 else float(fps), tpf)
    else:
        ticks_per_beat = division
        if ticks_per_beat == 0:
            raise MidiError("invalid time division (0 ticks per beat)")

    parsed = []  # (track, events, tempos)
    pos = head + 8 + header_len
    n = len(data)
    while pos + 8 <= n:
        cid = data[pos:pos + 4]
        size = struct.unpack(">I", data[pos + 4:pos + 8])[0]
        start = pos + 8
        end = min(start + size, n)  # tolerate a truncated final chunk
        if cid == b"MTrk":
            parsed.append(_parse_track(data, start, end, len(parsed)))
        pos = start + size  # unknown ("alien") chunks are skipped
    if not parsed:
        raise MidiError("MIDI file contains no tracks")

    all_tempos = []
    for track_no, (_track, _events, tempos) in enumerate(parsed):
        for tick, order, tempo in tempos:
            all_tempos.append((tick, track_no, order, tempo))
    all_tempos.sort(key=lambda t: (t[0], t[1], t[2]))
    tempo_changes = [(tick, tempo) for tick, _t, _o, tempo in all_tempos]

    global_map = _TempoMap([(tick, i, tempo) for i, (tick, tempo) in enumerate(tempo_changes)],
                           ticks_per_beat, smpte)
    tracks = []
    duration = 0.0
    for track, events, tempos in parsed:
        if fmt == 2 and smpte is None:
            # Format 2: every track is an independent sequence with its own tempo map.
            tmap = _TempoMap([(tick, order, tempo) for tick, order, tempo in tempos], ticks_per_beat)
        else:
            tmap = global_map
        _pair_notes(track, events, tmap)
        duration = max(duration, tmap.seconds(track.end_tick))
        tracks.append(track)

    return MidiData(
        format=fmt,
        ticks_per_beat=ticks_per_beat,
        smpte=smpte,
        tracks=tracks,
        tempo_changes=tempo_changes,
        duration=duration,
    )


# --------------------------------------------------------------------------
# Note selection
# --------------------------------------------------------------------------


def select_notes(
    notes: Iterable[Note],
    *,
    tracks: Optional[set] = None,
    include_drums: bool = False,
    start: float = 0.0,
    end: Optional[float] = None,
    transpose: int = 0,
    speed: float = 1.0,
    merge_window: float = 0.001,
) -> list:
    """Filter, shift and clean up notes for animation.

    * keeps notes of the given track indices (all when *tracks* is None),
    * drops General MIDI drums unless *include_drums*,
    * keeps notes starting in ``[start, end)`` and shifts them so *start* is 0
      (*end* of None, or not after *start*, means "until the end"),
    * divides times by *speed* (2.0 plays twice as fast),
    * transposes and drops pitches outside 0..127,
    * merges duplicates of the same pitch struck within *merge_window* seconds
      (keeping the loudest), since one key cannot be struck twice at once.
    """
    if speed <= 0:
        raise ValueError("speed must be positive")
    use_end = end is not None and end > start
    picked = []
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
        s = max(0.0, (n.start - start) / speed)
        e = max(s, (n.end - start) / speed)
        picked.append(Note(s, e, pitch, n.velocity, n.channel, n.track))

    picked.sort(key=lambda n: (n.start, n.pitch, -n.velocity))
    merged = []
    last_index = {}  # pitch -> index in merged of its latest note
    for n in picked:
        i = last_index.get(n.pitch)
        if i is not None and n.start - merged[i].start <= merge_window:
            kept = merged[i]
            merged[i] = replace(kept, velocity=max(kept.velocity, n.velocity), end=max(kept.end, n.end))
            continue
        last_index[n.pitch] = len(merged)
        merged.append(n)
    return merged


# --------------------------------------------------------------------------
# Writing (used by tests and to export the demo song)
# --------------------------------------------------------------------------


def _vlq(value: int) -> bytes:
    if value < 0:
        raise ValueError("negative delta time")
    out = [value & 0x7F]
    value >>= 7
    while value:
        out.append(0x80 | (value & 0x7F))
        value >>= 7
    return bytes(reversed(out))


def _chunk(cid: bytes, payload: bytes) -> bytes:
    return cid + struct.pack(">I", len(payload)) + payload


def write_midi(
    notes: Sequence[Note],
    *,
    ticks_per_beat: int = 480,
    tempo: int = DEFAULT_TEMPO,
    track_names: Optional[dict] = None,
) -> bytes:
    """Encode notes as a format-1 SMF: a tempo track plus one track per ``Note.track``."""
    track_names = track_names or {}

    def to_tick(seconds: float) -> int:
        return max(0, round(seconds * 1e6 / tempo * ticks_per_beat))

    conductor = _vlq(0) + b"\xFF\x51\x03" + tempo.to_bytes(3, "big") + _vlq(0) + b"\xFF\x2F\x00"
    chunks = [_chunk(b"MTrk", conductor)]
    for track_index in sorted({n.track for n in notes}):
        events = []  # (tick, order, bytes)
        for n in notes:
            if n.track != track_index:
                continue
            on, off = to_tick(n.start), to_tick(n.end)
            off = max(off, on + 1)
            ch = n.channel & 0x0F
            events.append((on, 1, bytes([0x90 | ch, n.pitch & 0x7F, max(1, min(127, n.velocity))])))
            events.append((off, 0, bytes([0x80 | ch, n.pitch & 0x7F, 0])))
        events.sort(key=lambda e: (e[0], e[1]))
        body = bytearray()
        name = track_names.get(track_index)
        if name:
            raw = name.encode("utf-8")
            body += _vlq(0) + b"\xFF\x03" + _vlq(len(raw)) + raw
        last = 0
        for tick, _order, msg in events:
            body += _vlq(tick - last) + msg
            last = tick
        body += _vlq(0) + b"\xFF\x2F\x00"
        chunks.append(_chunk(b"MTrk", bytes(body)))

    header = _chunk(b"MThd", struct.pack(">HHH", 1, len(chunks), ticks_per_beat))
    return header + b"".join(chunks)
