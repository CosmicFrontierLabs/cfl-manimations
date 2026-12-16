"""Consistent fonts and evenly spaced text for animation scenes."""

from manim import DEFAULT_FONT_SIZE, Text, config, tempconfig

FONT = "Noto Sans"
MONO = "DejaVu Sans Mono"

# Pango rounds glyph advances to whole pixels at the size it is asked for, so
# small text comes out with uneven letter spacing. Laying it out this many
# times larger and shrinking the result keeps the spacing even.
TEXT_OVERSAMPLE = 4


def ui_text(text, **kw):
    """Text in the scene's sans font; used directly and as the constructor
    for axis numbers and DecimalNumber so every glyph comes from one face."""
    kw.setdefault("font", FONT)
    size = kw.pop("font_size", DEFAULT_FONT_SIZE)
    # Pango wraps lines at the configured pixel width, so the oversampled
    # layout needs a proportionally wider canvas or long captions fold.
    canvas = {"pixel_width": config.pixel_width * TEXT_OVERSAMPLE * 2, "pixel_height": config.pixel_height * TEXT_OVERSAMPLE}
    with tempconfig(canvas):
        mob = Text(text, font_size=size * TEXT_OVERSAMPLE, **kw)
    return mob.scale(1 / TEXT_OVERSAMPLE)
