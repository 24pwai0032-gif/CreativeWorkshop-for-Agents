"""What changed between two versions of a font, and whether text set in it will move."""
import json
import os
import unicodedata

from fontTools.pens.recordingPen import DecomposingRecordingPen
from fontTools.ttLib import TTFont

MOST = 200              # rows of a list; the counts are always complete
KINDS = {"kern": "kerning", "liga": "ligatures", "mark": "marks", "smcp": "small capitals", "tnum": "table figures",
         "onum": "old style figures", "frac": "fractions", "case": "capital punctuation", "zero": "slashed zero"}


class _Shape:
    """The outline of a glyph in shares of the em, so that fonts with 1000 and 2048 units can be compared."""

    def __init__(self, font):
        self.glyphs, self.em = font.getGlyphSet(), font["head"].unitsPerEm

    def width(self, name):
        return self.glyphs[name].width / self.em

    def drawn(self, name):
        pen = DecomposingRecordingPen(self.glyphs)
        self.glyphs[name].draw(pen)
        return [(step, tuple(None if point is None else (point[0] / self.em, point[1] / self.em) for point in points))
                for step, points in pen.value]


def _apart(one, two, slack):
    """Whether two outlines differ by more than rounding."""
    if len(one) != len(two):
        return True
    for (step, points), (other, moved) in zip(one, two):
        if step != other or len(points) != len(moved):
            return True
        for a, b in zip(points, moved):
            if (a is None) != (b is None) or a and max(abs(a[0] - b[0]), abs(a[1] - b[1])) > slack:
                return True
    return False


def _row(code, **more):
    try:
        name = unicodedata.name(chr(code)).capitalize()
    except ValueError:
        name = ""
    return {"character": chr(code) if chr(code).isprintable() else "", "code": f"U+{code:04X}", "name": name, **more}


def _lines(font):
    """What decides the distance between two lines of text, in shares of the em."""
    em, os2, hhea = font["head"].unitsPerEm, font.get("OS/2"), font["hhea"]
    found = {"ascent": hhea.ascent, "descent": hhea.descent, "line_gap": hhea.lineGap}
    if os2:
        found.update(typo_ascent=os2.sTypoAscender, typo_descent=os2.sTypoDescender, typo_line_gap=os2.sTypoLineGap,
                     windows_ascent=os2.usWinAscent, windows_descent=os2.usWinDescent,
                     **({"x_height": os2.sxHeight, "capital_height": os2.sCapHeight} if os2.version >= 2 else {}))
    return {key: round(value / em, 4) for key, value in found.items()}


def _features(font):
    return {record.FeatureTag for tag in ("GSUB", "GPOS") if tag in font and font[tag].table and font[tag].table.FeatureList
            for record in font[tag].table.FeatureList.FeatureRecord} | ({"kern"} if "kern" in font else set())


def _facts(font, name_of):
    os2 = font.get("OS/2")
    axes = [f"{axis.axisTag} {axis.minValue:g} to {axis.maxValue:g}" for axis in font["fvar"].axes] if "fvar" in font else []
    return {"family": str(name_of(font, 16) or name_of(font, 1) or ""), "style": str(name_of(font, 17) or name_of(font, 2) or ""),
            "version": str(name_of(font, 5) or ""), "copyright": str(name_of(font, 0) or ""), "license": str(name_of(font, 13) or ""),
            "weight": os2.usWeightClass if os2 else None, "units_per_em": font["head"].unitsPerEm, "variable_axes": axes}


def _changed(one, two):
    return {key: {"before": one.get(key), "after": two.get(key)} for key in [*one, *(k for k in two if k not in one)]
            if one.get(key) != two.get(key)}


def write(before, after, s, out_dir, characters, name_of):
    slack = float(s.get("tolerance", 0.1)) / 100
    with TTFont(before) as old, TTFont(after) as new:
        chars, other = characters(old), characters(new)
        if not chars or not other:
            raise ValueError("a font that shows no characters cannot be compared")
        both = sorted(set(chars) & set(other))
        shapes, news = _Shape(old), _Shape(new)
        moved, drawn, seen = [], [], {}
        for code in both:
            pair = chars[code], other[code]
            if pair not in seen:                # Latin A and Greek Alpha often share one glyph
                seen[pair] = (shapes.width(pair[0]), news.width(pair[1]), _apart(shapes.drawn(pair[0]), news.drawn(pair[1]), slack))
            wide, wider, redrawn = seen[pair]
            if abs(wide - wider) > slack:
                moved.append(_row(code, before=round(wide, 4), after=round(wider, 4)))
            if redrawn:
                drawn.append(_row(code))
        gone, added = sorted(set(chars) - set(other)), sorted(set(other) - set(chars))
        lines, features = _changed(_lines(old), _lines(new)), (_features(old), _features(new))
        report = {
            "same_layout": not (gone or moved or lines or "kern" in features[0] ^ features[1]),
            "characters": {"before": len(chars), "after": len(other), "removed": len(gone), "added": len(added),
                           "new_width": len(moved), "redrawn": len(drawn)},
            "removed": [_row(code) for code in gone[:MOST]], "added": [_row(code) for code in added[:MOST]],
            "new_width": moved[:MOST], "redrawn": drawn[:MOST], "line_height": lines,
            "features": {"removed": [f"{tag} ({KINDS[tag]})" if tag in KINDS else tag for tag in sorted(features[0] - features[1])],
                         "added": [f"{tag} ({KINDS[tag]})" if tag in KINDS else tag for tag in sorted(features[1] - features[0])]},
            "facts": _changed(_facts(old, name_of), _facts(new, name_of)),
        }
    count = report["characters"]
    advice = []
    if gone:
        advice.append(f"{len(gone)} characters are gone. Text that uses them will show another font or empty boxes.")
    if moved:
        advice.append(f"{len(moved)} characters have a new width, so lines of text will break in other places.")
    if lines:
        advice.append("The line height changed, so text blocks become taller or shorter.")
    if "kern" in features[0] - features[1]:
        advice.append("The kerning is gone, so pairs such as AV stand farther apart.")
    if drawn and not moved:
        advice.append(f"{len(drawn)} characters were redrawn at the same width. Text stays in place but looks different.")
    if not advice:
        advice.append("Text will look and break as before.")
    report = {"advice": advice, **report}
    out = os.path.join(out_dir, "font-changes.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    return {"report": {"path": out, "format": "json", "props": {"same_layout": report["same_layout"], **{
        key: count[key] for key in ("removed", "added", "new_width", "redrawn")}}}}
