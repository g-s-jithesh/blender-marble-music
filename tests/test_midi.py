import struct

import pytest

from marble_music import midi
from marble_music.midi import MidiError, Note, parse_midi, select_notes, write_midi


def smf(tracks, fmt=1, division=480):
    data = b"MThd" + struct.pack(">IHHH", 6, fmt, len(tracks), division)
    for body in tracks:
        data += b"MTrk" + struct.pack(">I", len(body)) + body
    return data


def ev(delta, *payload):
    return midi._vlq(delta) + bytes(payload)


EOT = ev(0, 0xFF, 0x2F, 0x00)


def tempo(delta, usec):
    return ev(delta, 0xFF, 0x51, 0x03) + usec.to_bytes(3, "big")


def triples(notes):
    return [(n.pitch, round(n.start, 9), round(n.end, 9)) for n in notes]


def test_vlq_roundtrip():
    for value in (0, 1, 127, 128, 255, 16383, 16384, 0x0FFFFFFF):
        encoded = midi._vlq(value)
        assert midi._read_vlq(encoded, 0, len(encoded)) == (value, len(encoded))
    with pytest.raises(MidiError):
        midi._read_vlq(b"\xff\xff\xff\xff\x01", 0, 5)


def test_writer_reader_roundtrip():
    notes = [
        Note(0.0, 0.5, 60, 100, 0, 0),
        Note(0.25, 1.0, 64, 80, 1, 1),
        Note(1.5, 2.0, 67, 90, 0, 0),
    ]
    data = parse_midi(write_midi(notes, tempo=600_000, track_names={0: "Lead", 1: "Pad"}))
    assert data.format == 1 and data.ticks_per_beat == 480
    assert [t.name for t in data.tracks] == ["", "Lead", "Pad"]  # conductor track first
    got = data.all_notes()
    assert triples(got) == [(60, 0.0, 0.5), (64, 0.25, 1.0), (67, 1.5, 2.0)]
    assert [n.velocity for n in got] == [100, 80, 90]
    assert [n.track for n in got] == [1, 2, 1]
    assert abs(data.initial_bpm - 100.0) < 1e-9


def test_running_status_and_velocity_zero_note_off():
    body = ev(0, 0x90, 60, 100) + ev(0, 64, 90) + ev(480, 60, 0) + ev(0, 64, 0) + EOT
    notes = parse_midi(smf([body], fmt=0)).all_notes()
    assert triples(notes) == [(60, 0.0, 0.5), (64, 0.0, 0.5)]
    assert [n.velocity for n in notes] == [100, 90]


def test_tempo_change_mid_song():
    conductor = tempo(0, 500_000) + tempo(960, 250_000) + EOT  # 120 BPM, then 240 BPM at 1.0 s
    body = ev(0, 0x90, 60, 100) + ev(960, 0x80, 60, 0) + ev(0, 0x90, 62, 100) + ev(480, 0x80, 62, 0) + EOT
    data = parse_midi(smf([conductor, body]))
    assert triples(data.all_notes()) == [(60, 0.0, 1.0), (62, 1.0, 1.25)]
    assert abs(data.duration - 1.25) < 1e-12


def test_tempo_event_in_a_note_track_applies_to_all_tracks():
    a = ev(0, 0x90, 60, 100) + tempo(480, 1_000_000) + ev(0, 0x80, 60, 0) + EOT  # 60 BPM after 0.5 s
    b = ev(960, 0x90, 67, 100) + ev(480, 0x80, 67, 0) + EOT
    notes = parse_midi(smf([a, b])).all_notes()
    assert triples(notes) == [(60, 0.0, 0.5), (67, 1.5, 2.5)]


def test_same_tick_tempo_changes_last_one_wins():
    conductor = tempo(0, 500_000) + tempo(0, 1_000_000) + EOT
    body = ev(480, 0x90, 60, 100) + ev(480, 0x80, 60, 0) + EOT
    assert triples(parse_midi(smf([conductor, body])).all_notes()) == [(60, 1.0, 2.0)]


def test_format2_tracks_keep_their_own_tempo():
    a = tempo(0, 1_000_000) + ev(0, 0x90, 60, 100) + ev(480, 0x80, 60, 0) + EOT
    b = ev(0, 0x90, 62, 100) + ev(480, 0x80, 62, 0) + EOT
    notes = parse_midi(smf([a, b], fmt=2)).all_notes()
    assert triples(notes) == [(60, 0.0, 1.0), (62, 0.0, 0.5)]


def test_smpte_division():
    division = ((256 - 25) << 8) | 40  # -25 fps, 40 ticks per frame -> 1 ms per tick
    body = ev(1000, 0x90, 60, 100) + ev(500, 0x80, 60, 0) + EOT
    data = parse_midi(smpte_file := smf([body], fmt=0, division=division))
    assert data.smpte == (25.0, 40) and data.ticks_per_beat is None
    assert triples(data.all_notes()) == [(60, 1.0, 1.5)]
    assert smpte_file[12:14] == bytes([0xE7, 0x28])


def test_riff_rmid_wrapper():
    inner = smf([ev(0, 0x90, 72, 100) + ev(480, 0x80, 72, 0) + EOT], fmt=0)
    payload = b"RMID" + b"data" + struct.pack("<I", len(inner)) + inner
    riff = b"RIFF" + struct.pack("<I", len(payload)) + payload
    assert triples(parse_midi(riff).all_notes()) == [(72, 0.0, 0.5)]


def test_missing_end_of_track_and_truncated_chunk():
    body = ev(0, 0x90, 60, 100) + ev(480, 0x80, 60, 0) + ev(0, 0x90, 62, 100)
    data = smf([body], fmt=0)
    data = data[:-1]  # cut the last data byte of the final note-on
    notes = parse_midi(data).all_notes()
    assert triples(notes) == [(60, 0.0, 0.5)]


def test_overlapping_same_pitch_pairs_first_in_first_out():
    body = (
        ev(0, 0x90, 60, 100) + ev(240, 0x90, 60, 50)
        + ev(240, 0x80, 60, 0) + ev(240, 0x80, 60, 0) + EOT
    )
    notes = parse_midi(smf([body], fmt=0)).all_notes()
    assert triples(notes) == [(60, 0.0, 0.5), (60, 0.25, 0.75)]
    assert [n.velocity for n in notes] == [100, 50]


def test_unterminated_note_ends_with_its_track():
    body = ev(0, 0x90, 60, 100) + ev(960, 0xFF, 0x2F, 0x00)
    assert triples(parse_midi(smf([body], fmt=0)).all_notes()) == [(60, 0.0, 1.0)]


def test_sysex_meta_and_stray_bytes_are_skipped():
    sysex = ev(0, 0xF0, 0x03, 0x7E, 0x7F, 0xF7)
    text = ev(0, 0xFF, 0x01, 0x02) + b"hi"
    body = (
        ev(0, 0x90, 60, 100) + sysex + text + ev(0, 0xF8)  # timing clock (stray real-time)
        + ev(0, 62, 100)  # running status survives meta and SysEx
        + ev(480, 0x80, 60, 0) + ev(0, 62, 0) + EOT
    )
    assert triples(parse_midi(smf([body], fmt=0)).all_notes()) == [(60, 0.0, 0.5), (62, 0.0, 0.5)]


def test_alien_chunks_and_junk_before_header_are_tolerated():
    body = ev(0, 0x90, 60, 100) + ev(480, 0x80, 60, 0) + EOT
    data = smf([body], fmt=0)
    alien = b"XFIH" + struct.pack(">I", 3) + b"abc"
    data = b"\x00" * 16 + data[:14] + alien + data[14:]
    assert triples(parse_midi(data).all_notes()) == [(60, 0.0, 0.5)]


def test_track_name_programs_channels_and_drums():
    piano = ev(0, 0xFF, 0x03, 0x05) + b"Piano" + ev(0, 0xC0, 4) + ev(0, 0x90, 60, 100) + ev(480, 0x80, 60, 0) + EOT
    drums = ev(0, 0x99, 36, 120) + ev(120, 0x89, 36, 0) + EOT
    data = parse_midi(smf([piano, drums]))
    assert data.tracks[0].name == "Piano" and data.tracks[0].programs == {0: 4}
    assert not data.tracks[0].is_drum and data.tracks[1].is_drum
    assert "Piano" in data.tracks[0].label() and "ch 1" in data.tracks[0].label()
    assert data.note_count == 2


@pytest.mark.parametrize(
    "blob",
    [b"", b"hello world", b"MThd\x00\x00\x00\x06\x00\x03\x00\x01\x01\xe0", b"MThd\x00\x00\x00\x06\x00\x00\x00\x01\x00\x00"],
)
def test_invalid_data_raises(blob):
    with pytest.raises(MidiError):
        parse_midi(blob)


def test_data_byte_without_status_raises():
    with pytest.raises(MidiError):
        parse_midi(smf([ev(0, 60, 100) + EOT], fmt=0))


def test_select_notes_filters_shifts_and_transposes():
    notes = [
        Note(0.5, 1.0, 60, 100, 0, 0),
        Note(1.0, 1.5, 62, 100, 0, 1),
        Note(2.0, 2.5, 36, 100, 9, 1),  # drum
        Note(3.0, 3.5, 127, 100, 0, 0),
        Note(5.0, 5.5, 64, 100, 0, 0),
    ]
    out = select_notes(notes, tracks={0, 1}, start=1.0, end=4.0, transpose=1, speed=2.0)
    assert [(n.pitch, n.start, n.end) for n in out] == [(63, 0.0, 0.25)]  # 127+1 dropped
    with_drums = select_notes(notes, include_drums=True)
    assert any(n.channel == 9 for n in with_drums)
    assert len(select_notes(notes, tracks={0})) == 3


def test_select_notes_merges_duplicate_strikes():
    notes = [Note(1.0, 1.2, 60, 40, 0, 0), Note(1.0004, 1.5, 60, 90, 0, 1), Note(1.0, 1.1, 64, 70, 0, 0)]
    out = select_notes(notes)
    assert [(n.pitch, n.velocity, n.end) for n in out] == [(60, 90, 1.5), (64, 70, 1.1)]
