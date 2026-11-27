"""Draw every panel against a fake layout to catch bad property/operator names."""

import types

import pytest

bpy = pytest.importorskip("bpy")

import marble_music  # noqa: E402
from marble_music import props, ui  # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def addon():
    marble_music.register()
    yield
    marble_music.unregister()


class FakeLayout:
    def __init__(self, log):
        self.log = log

    def __setattr__(self, name, value):
        object.__setattr__(self, name, value)

    def _child(self, *args, **kwargs):
        return FakeLayout(self.log)

    row = column = box = split = _child

    def prop(self, data, name, **kwargs):
        assert name in data.bl_rna.properties, f"unknown property {name!r}"
        self.log.append(("prop", name))

    def operator(self, idname, **kwargs):
        module, op = idname.split(".")
        assert hasattr(getattr(bpy.ops, module), op), f"unknown operator {idname!r}"
        self.log.append(("operator", idname))

    def label(self, **kwargs):
        self.log.append(("label", kwargs.get("text")))

    def template_list(self, list_type, list_id, data, prop, active_data, active_prop, **kwargs):
        assert hasattr(bpy.types, list_type)
        assert prop in data.bl_rna.properties and active_prop in active_data.bl_rna.properties
        self.log.append(("list", prop))


def draw_all(context):
    log = []
    for cls in ui.CLASSES:
        if not issubclass(cls, bpy.types.Panel):
            continue
        fake = types.SimpleNamespace(layout=FakeLayout(log))
        fake.setup = lambda ctx, fake=fake: ui._SubPanel.setup(fake, ctx)
        cls.draw(fake, context)
    return log


@pytest.mark.parametrize("style", ["CLASSIC", "GLASS_KEYS", "LADDER"])
@pytest.mark.parametrize("source", ["MIDI", "DEMO"])
@pytest.mark.parametrize("mode", ["PIPES", "BOUNCE", "DROP"])
@pytest.mark.parametrize("audio", ["SYNTH", "FILE", "NONE"])
def test_panels_draw(style, source, mode, audio):
    s = bpy.context.scene.marble_music
    s.style = style
    s.source, s.mode, s.audio_mode, s.color_mode, s.layout = source, mode, audio, "SINGLE", "ARC"
    if not len(s.tracks):
        item = s.tracks.add()
        item.label = "Track 1"
    log = draw_all(bpy.context)
    drawn = {name for kind, name in log if kind == "prop"}
    assert "style" in drawn and "key_color" in drawn
    assert ("layout" in drawn) == (style == "CLASSIC")
    if style == "LADDER":  # one marble: no marble modes, launchers or key sizes
        assert {"ladder_shape", "ladder_merge", "ball_radius", "restitution"} <= drawn
        assert not drawn & {"mode", "min_gap", "flight_time", "key_width", "drop_height"}
    else:
        assert "mode" in drawn and not drawn & {"ladder_shape", "ladder_merge"}
        assert ("bounce" in mode.lower()) == ("min_gap" in drawn)
    assert ("operator", "marble_music.generate") in log


def test_copy_settings_copies_everything():
    a = bpy.data.scenes.new("copy a").marble_music
    b = bpy.data.scenes.new("copy b").marble_music
    a.mode, a.layout, a.gravity, a.timbre = "BOUNCE", "SPIRAL", 3.5, "VIBRAPHONE"
    item = a.tracks.add()
    item.index, item.label, item.use = 3, "Bass", False
    props.copy_settings(a, b)
    for prop in a.bl_rna.properties:
        if prop.identifier not in ("rna_type", "tracks") and not prop.is_readonly:
            assert getattr(b, prop.identifier) == getattr(a, prop.identifier) or prop.identifier == "name"
    assert [(t.index, t.label, t.use) for t in b.tracks] == [(3, "Bass", False)]
