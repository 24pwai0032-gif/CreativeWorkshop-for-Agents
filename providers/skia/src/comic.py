"""Draw a comic page from pictures and a script."""
import os
import re

import numpy as np
import skia
from PIL import Image

import page
from balloons import Balloon, mouths, place
from letters import Writer, right_to_left
from script import read
from stop import Stop

DPI = 300
SCROLL = 1080                   # pixels across, for phones


def _colour(value, name):
    found = re.fullmatch(r"#?([0-9a-fA-F]{3}|[0-9a-fA-F]{6})", str(value).strip())
    if not found:
        raise Stop("setting.invalid", f"{name} has {value!r}, which is not a colour", "use a hex colour such as #ffffff")
    short = found[1]
    short = "".join(c * 2 for c in short) if len(short) == 3 else short
    return skia.Color(*(int(short[i:i + 2], 16) for i in (0, 2, 4)))


def _fill(colour):
    return skia.Paint(Color=colour, AntiAlias=True)


def _pen(colour, width, dashes=None):
    pen = skia.Paint(Color=colour, AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=width, StrokeJoin=skia.Paint.kRound_Join, StrokeCap=skia.Paint.kRound_Cap)
    if dashes:
        pen.setPathEffect(skia.DashPathEffect.Make(dashes, 0))
    return pen


def _prepare(panels, boxes, cuts, seen, writer, size, capitals, mirrored, inset):
    """All balloons in their places with letters of this size, or the number of the panel that is too full."""
    out = []
    for number, (lines, box, cut, look) in enumerate(zip(panels, boxes, cuts, seen), 1):
        wide, tall = box[2] - box[0], box[3] - box[1]
        balloons = []
        for line in lines:
            letters = size
            if line.kind == "sound":
                letters = min(size * 4.5, tall * 0.22)
                letters *= min(1.0, wide * 0.55 / max(1.0, writer.width(line.text.upper(), letters, "sound")))
            balloons.append(Balloon(line, writer, letters, wide * (0.75 if line.kind == "caption" else 0.52), capitals))
        spots = mouths(lines, box, cut, mirrored)
        # Sounds come last: they stand where the talk leaves room.
        order = [b for b in balloons if b.line.kind != "sound"] + [b for b in balloons if b.line.kind == "sound"]
        if order and not place(order, box, look, spots, mirrored, inset):
            return number
        out.append((order, spots))
    return out


def draw(pictures, script, font, settings, out_dir):
    images = page.pictures(pictures)
    title, panels = read(script) if script else ("", [])
    if len(panels) > len(images):
        raise Stop("script.more-panels", f"the script has {len(panels)} panels, and there are {len(images)} pictures", "add pictures, or put lines of one panel together without an empty line")
    panels += [[] for _ in range(len(images) - len(panels))]
    words = " ".join([title] + [line.text for lines in panels for line in lines])
    direction = settings.get("direction", "auto")
    mirrored = right_to_left(words) if direction == "auto" else direction == "right-to-left"
    paper = settings.get("page", "comic")
    if paper == "scroll":
        width, height = SCROLL, None
    else:
        width, height = (round(side * DPI) for side in page.PAPERS[paper])
    short = width if height is None else min(width, height)
    margin = round(short * float(settings.get("margin", 4)) / 100)
    gap = round(short * float(settings.get("gap", 1.6)) / 100)
    ink, paper_colour = skia.Color(20, 20, 20), _colour(settings.get("background", "#ffffff"), "background")
    dark = sum(channel * weight for channel, weight in ((skia.ColorGetR(paper_colour), 0.3), (skia.ColorGetG(paper_colour), 0.59), (skia.ColorGetB(paper_colour), 0.11))) < 110
    writer = Writer(font)

    top, heading = margin, None
    if title:
        big = short * 0.075
        big *= min(1.0, (width - 2 * margin) / max(1.0, writer.width(title.upper(), big, "sound")))
        heading = title.upper(), big, (width - writer.width(title.upper(), big, "sound")) / 2, top + big * 0.8
        top += round(big * 1.15)
    boxes, bottom = page.layout(settings.get("rows", "auto"), [image.width / image.height for image in images],
                                (margin, top, width - margin, None if height is None else height - margin), gap, mirrored)
    if height is None:
        height = round(bottom + margin)
        if height > 30000:
            raise Stop("page.too-long", f"the page would be {height} pixels high", "use fewer pictures")

    line_width = short * float(settings.get("border", 0.3)) / 100
    seen, crops = [], []
    for image, box, lines in zip(images, boxes, panels):
        look = page.detail(image)
        cut = page.crop(image, look, (box[2] - box[0]) / (box[3] - box[1]), {line.spot for line in lines if line.spot})
        crops.append(cut)
        kx, ky = look.shape[1] / image.width, look.shape[0] / image.height
        part = look[int(cut[1] * ky):max(int(cut[1] * ky) + 1, round(cut[3] * ky)), int(cut[0] * kx):max(int(cut[0] * kx) + 1, round(cut[2] * kx))]
        seen.append(part)
    shares = [(cut[0] / image.width, cut[1] / image.height, cut[2] / image.width, cut[3] / image.height) for image, cut in zip(images, crops)]
    wanted = float(settings.get("text_size", 0)) or (3.3 if paper == "scroll" else 1.75)
    size = short * wanted / 100
    capitals = bool(settings.get("uppercase", True))
    for shrink in (1, 0.93, 0.86, 0.8, 0.74, 0.68, 0.62):
        ready = _prepare(panels, boxes, shares, seen, writer, size * shrink, capitals, mirrored, max(line_width, short * 0.008))
        if not isinstance(ready, int):
            break
    else:
        raise Stop("comic.too-much-text", f"the words of panel {ready} do not fit into it", "shorten them, divide them over two pictures, or give the panel more room with rows")

    surface = skia.Surface(width, height)
    canvas = surface.getCanvas()
    canvas.clear(paper_colour)
    if heading:
        text, big, x, y = heading
        canvas.drawPath(writer.path(text, x, y, big, "sound"), _fill(skia.ColorWHITE if dark else ink))
    smooth = skia.SamplingOptions(skia.FilterMode.kLinear, skia.MipmapMode.kLinear)
    for image, box, cut in zip(images, boxes, crops):
        rect = skia.Rect.MakeLTRB(*box)
        pixels = np.dstack([np.asarray(image), np.full((image.height, image.width), 255, np.uint8)])
        canvas.drawImageRect(skia.Image.fromarray(pixels, colorType=skia.kRGBA_8888_ColorType), skia.Rect.MakeLTRB(*cut), rect, smooth)
        if line_width:
            canvas.drawRect(rect, _pen(ink, line_width))
    stroke = max(1.5, size * shrink * 0.085)
    for (balloons, spots), box in zip(ready, boxes):
        canvas.save()
        canvas.clipRect(skia.Rect.MakeLTRB(*box), skia.ClipOp.kIntersect, True)
        for balloon in balloons:
            if balloon.line.kind == "sound":
                _sound(canvas, balloon, ink)
                continue
            shape = balloon.shape(spots.get(balloon.line.who))
            canvas.drawPath(shape, _fill(skia.Color(255, 243, 200) if balloon.line.kind == "caption" else skia.ColorWHITE))
            canvas.drawPath(shape, _pen(ink, stroke * (1.5 if balloon.line.kind == "shout" else 1), [stroke * 2.6, stroke * 2.4] if balloon.line.kind == "whisper" else None))
            for path in balloon.words():
                canvas.drawPath(path, _fill(ink))
        canvas.restore()
        if line_width:
            canvas.drawRect(skia.Rect.MakeLTRB(*box), _pen(ink, line_width))
    out = os.path.join(out_dir, "comic.png")
    Image.fromarray(surface.toarray(colorType=skia.kRGBA_8888_ColorType)[:, :, :3]).save(out, dpi=(DPI, DPI) if paper != "scroll" else None, compress_level=6)
    props = {"format": "png", "width": width, "height": height, "panels": len(images), "balloons": sum(len(found[0]) for found in ready), "text_percent": round(wanted * shrink, 2)}
    return {"image": {"path": out, "format": "png", "props": props}}


def _sound(canvas, balloon, ink):
    """A sound effect: slanted, yellow, with a thick outline."""
    x, y = balloon.centre
    canvas.save()
    canvas.rotate(-7, x, y)
    for path in balloon.words():
        canvas.drawPath(path, _pen(ink, balloon.size * 0.17))
        canvas.drawPath(path, _pen(skia.ColorWHITE, balloon.size * 0.07))
        canvas.drawPath(path, _fill(skia.Color(255, 205, 0)))
    canvas.restore()
