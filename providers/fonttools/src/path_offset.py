"""Grow or shrink the shapes of an SVG, or draw one line around all of them."""
import os
import tempfile
import xml.etree.ElementTree as ET

import pathops
from fontTools.pens.svgPathPen import SVGPathPen

import icon_font
from icon_font import CUT, JOINS, UNION


def _data(path, scale):
    pen = SVGPathPen(None, ntos=lambda n: f"{n:.4f}".rstrip("0").rstrip("."))
    path.transform(1 / scale, 0, 0, 1 / scale, 0, 0).draw(pen)
    return pen.getCommands()


def _grown(shape, by, corner):
    """The shape with a border of that width added, or taken away when it is negative."""
    border = pathops.Path(shape)
    border.stroke(2 * abs(by), icon_font.CAPS["butt"], JOINS[corner], 4)
    border.convertConicsToQuads(0.25)
    return icon_font._combine(shape, border, UNION if by > 0 else CUT)


def _solid(shape):
    """The shape without its holes: the outlines that lie inside another one are dropped."""
    parts = [pathops.Path(contour) for contour in shape.contours]
    whole = pathops.Path()
    for part in sorted(parts, key=lambda p: -abs(p.area)):
        if part.clockwise != parts[0].clockwise:
            part.reverse()
        whole = icon_font._combine(whole, part, UNION) if not icon_font._empty(whole) else part
    return whole


def write(source, s, out_dir):
    with open(source, "rb") as f, tempfile.TemporaryDirectory() as folder:
        root = icon_font._simplify(f.read(), folder)
    by, corner, whole = float(s.get("distance", 2)), str(s.get("corners", "round")), str(s.get("apply", "around-all")) == "around-all"
    if not by:
        raise ValueError("distance is 0, so nothing would change. A positive number grows, a negative one shrinks")
    drawing, SVG = icon_font.Drawing(root), icon_font.SVG
    scale = drawing.scale
    # A straight line also has a fill, but one without any area.
    shapes = [part for part in drawing.shapes if part[0].bounds[0] < part[0].bounds[2] and part[0].bounds[1] < part[0].bounds[3]]
    if not shapes:
        raise ValueError("the drawing shows no shapes")
    made, gone = [], 0
    if whole:
        shape = pathops.Path()
        for part, _, _ in shapes:
            shape = icon_font._combine(shape, part, UNION)
        if s.get("fill_holes", True):
            shape = _solid(shape)
        shape = _grown(shape, by * scale, corner)
        if icon_font._empty(shape):
            raise ValueError(f"nothing is left: every part is thinner than {2 * abs(by):g}")
        made.append((shape, str(s.get("color", "#ffffff")), 1.0))
    else:
        for part, color, alpha in shapes:
            if color == "gradient":
                raise ValueError("a shape with a gradient cannot be resized on its own. Give it one colour, or use around-all")
            shape = _grown(part, by * scale, corner)
            if icon_font._empty(shape):
                gone += 1
            else:
                made.append((shape, color, alpha))
        if not made:
            raise ValueError(f"nothing is left: every shape is thinner than {2 * abs(by):g}")
    width, height = float(root.get("width")), float(root.get("height"))
    boxes = [shape.bounds for shape, _, _ in made]
    left, top = min(0, *(box[0] / scale for box in boxes)), min(0, *(box[1] / scale for box in boxes))
    right, bottom = max(width, *(box[2] / scale for box in boxes)), max(height, *(box[3] / scale for box in boxes))
    # The page grows with the shapes, or the new border would be cut off.
    size = [f"{n:.4f}".rstrip("0").rstrip(".") for n in (left, top, right - left, bottom - top)]
    size = ["0" if n == "-0" else n for n in size]
    result = ET.Element(f"{SVG}svg", {"width": size[2], "height": size[3], "viewBox": " ".join(size)})
    for shape, color, alpha in made:
        look = {"d": _data(shape, scale), "fill": color}
        if whole and str(s.get("show", "fill")) == "line":
            look = {"d": look["d"], "fill": "none", "stroke": color, "stroke-width": f"{float(s.get('line_width', 0.5)):g}"}
        if alpha < 1:
            look["fill-opacity"] = f"{alpha:g}"
        ET.SubElement(result, f"{SVG}path", {"id": "outline", **look} if whole else look)
    if whole and s.get("keep_drawing", True):
        group = ET.SubElement(result, f"{SVG}g", {"id": "drawing"})
        group.extend(list(root))
    ET.register_namespace("", SVG[1:-1])
    ET.register_namespace("xlink", "http://www.w3.org/1999/xlink")
    out = os.path.join(out_dir, "offset.svg")
    ET.ElementTree(result).write(out, encoding="utf-8")
    return {"vector": {"path": out, "format": "svg", "props": {
        "shapes": len(made), "vanished": gone, "width": round(right - left, 4), "height": round(bottom - top, 4),
        "bytes": os.path.getsize(out)}}}
