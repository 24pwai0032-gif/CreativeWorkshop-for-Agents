"""Cut a solid model into flat layers and lay their outlines out on a sheet, in millimetres."""
import math

import numpy as np
import trimesh

MOST = 400          # layers; more than that is a wrong unit, not a model to glue together
# Seen from above, with nothing mirrored: which way each axis runs on the sheet, whose y points down.
ACROSS = {0: ((1, 1), (2, -1)), 1: ((0, 1), (2, 1)), 2: ((0, 1), (1, -1))}
# The seven strokes of a digit in a box 1 wide and 2 high. Cutters often lack fonts, but every one draws lines.
STROKES = {"a": (0, 0, 1, 0), "b": (1, 0, 1, 1), "c": (1, 1, 1, 2), "d": (0, 2, 1, 2),
           "e": (0, 1, 0, 2), "f": (0, 0, 0, 1), "g": (0, 1, 1, 1)}
DIGITS = ("abcdef", "bc", "abged", "abgcd", "fgbc", "afgcd", "afgecd", "abc", "abcdefg", "abcdfg")


def _loops(segments, grain):
    """Join loose cut lines into closed outlines."""
    keys = np.rint(segments / grain).astype(np.int64)
    ends, points = {}, {}
    for n, (one, two) in enumerate(keys.tolist()):
        one, two = tuple(one), tuple(two)
        if one == two:
            continue
        points.setdefault(one, segments[n, 0])
        points.setdefault(two, segments[n, 1])
        ends.setdefault(one, []).append((n, two))
        ends.setdefault(two, []).append((n, one))
    used, loops = set(), []
    for start in ends:
        while True:
            loop, at = [start], start
            while True:
                step = next(((n, to) for n, to in ends[at] if n not in used), None)
                if step is None:
                    break
                used.add(step[0])
                at = step[1]
                if at == start:
                    break
                loop.append(at)
            if at != start or len(loop) < 3:
                break
            loops.append(_straightened(np.array([points[key] for key in loop]), grain))
    return [loop for loop in loops if len(loop) >= 3]


def _straightened(loop, grain):
    """Leave out points in the middle of a straight line: triangles add one wherever two of them meet."""
    while len(loop) > 3:
        before, after = np.roll(loop, 1, axis=0), np.roll(loop, -1, axis=0)
        along = after - before
        length = np.maximum(np.hypot(*along.T), 1e-12)
        away = np.abs(along[:, 0] * (loop - before)[:, 1] - along[:, 1] * (loop - before)[:, 0]) / length
        spare = away < grain * 4
        spare[1:] &= ~spare[:-1]            # never two neighbours at once, so a gentle curve stays a curve
        if spare[0] and spare[-1]:
            spare[0] = False
        if not spare.any() or (~spare).sum() < 3:
            break
        loop = loop[~spare]
    return loop


def _layers(mesh, axis, thickness, grain):
    """The outlines in the middle of every layer, from the bottom up."""
    low, high = mesh.bounds[:, axis]
    count = max(1, math.ceil((high - low) / thickness - 1e-6))
    if count > MOST:
        raise ValueError(f"the model is {high - low:g} mm high and would need {count} layers of {thickness:g} mm. "
                         f"Give its real height with 'height', or use thicker material (at most {MOST} layers)")
    normal = np.eye(3)[axis]
    for n in range(count):
        bottom = low + n * thickness
        # A little off the exact middle, where a flat face or a corner of the model often lies.
        level = bottom + (min(high, bottom + thickness) - bottom) * 0.5000173
        cut = trimesh.intersections.mesh_plane(mesh, normal, normal * level)
        flat = np.stack([cut[:, :, a] * sign for a, sign in ACROSS[axis]], axis=-1) if len(cut) else np.zeros((0, 2, 2))
        yield _loops(flat, grain)


def _roomiest(loops, height):
    """The middle of the widest solid stretch, for the number, and how wide it is there."""
    points = np.vstack(loops)
    top, bottom = points[:, 1].min(), points[:, 1].max()
    best = (0.0, 0.0, 0.0)

    def solid(y):
        crossings = []
        for loop in loops:
            after = np.roll(loop, -1, axis=0)
            hit = (loop[:, 1] <= y) != (after[:, 1] <= y)
            a, b = loop[hit], after[hit]
            crossings += (a[:, 0] + (y - a[:, 1]) / (b[:, 1] - a[:, 1]) * (b[:, 0] - a[:, 0])).tolist()
        crossings.sort()
        return list(zip(crossings[::2], crossings[1::2]))

    for share in np.linspace(0.1, 0.9, 17):
        y = top + (bottom - top) * share
        rows = [solid(y + height * part) for part in (-0.7, 0, 0.7)]
        for left, right in rows[1]:
            for near in (rows[0], rows[2]):         # the number needs room above and below its middle too
                left, right = max(((max(left, a), min(right, b)) for a, b in near), key=lambda r: r[1] - r[0],
                                  default=(left, left))
            if right - left > best[2]:
                best = ((left + right) / 2, y, right - left)
    return best


def _number(text, x, y, height):
    wide, gap = height / 2, height / 4
    left = x - (len(text) * wide + (len(text) - 1) * gap) / 2
    lines = []
    for n, digit in enumerate(text):
        for stroke in DIGITS[int(digit)]:
            x1, y1, x2, y2 = STROKES[stroke]
            at = left + n * (wide + gap)
            lines.append(f"M{at + x1 * wide:.3f} {y - wide + y1 * wide:.3f}L{at + x2 * wide:.3f} {y - wide + y2 * wide:.3f}")
    return "".join(lines)


def write(mesh, axis, s, out):
    thickness, gap = float(s.get("thickness", 3)), float(s.get("gap", 3))
    height, sheet = float(s.get("height", 0)), float(s.get("sheet_width", 600))
    tall = float(mesh.extents[axis])
    if tall <= 0:
        raise ValueError("the model is flat, so there is nothing to cut into layers")
    if height:
        mesh.apply_scale(height / tall)
    grain = max(1e-6, float(mesh.extents.max()) * 1e-6)
    cuts, marks, x, y, row, widest, pieces, empty = [], [], gap, gap, 0.0, 0.0, 0, 0
    for n, loops in enumerate(_layers(mesh, axis, thickness, grain), start=1):
        if not loops:
            empty += 1
            continue
        points = np.vstack(loops)
        low, size = points.min(axis=0), np.ptp(points, axis=0)
        if size[0] + 2 * gap > sheet:
            raise ValueError(f"layer {n} is {size[0]:.0f} mm wide and does not fit on a sheet of {sheet:g} mm. "
                             "Make the model smaller with 'height', or the sheet wider with 'sheet_width'")
        if x + size[0] + gap > sheet:
            x, y, row = gap, y + row + gap, 0.0
        loops = [loop - low + (x, y) for loop in loops]
        path = "".join("M" + "L".join(f"{px:.3f} {py:.3f}" for px, py in loop) + "Z" for loop in loops)
        cuts.append(f'<path id="layer-{n}" d="{path}"/>')
        pieces += len(loops)
        if s.get("numbers", True):
            text, high = str(n), 5.0
            px, py, room = _roomiest(loops, high)
            # Smaller digits for a thin part; a number too small to read is left out.
            high = min(high, room / (0.75 * len(text) + 0.5))
            if high >= 1.5:
                marks.append(f'<path id="number-{n}" d="{_number(text, px, py, high)}"/>')
        x, row, widest = x + size[0] + gap, max(row, size[1]), max(widest, x + size[0] + gap)
    if not cuts:
        raise ValueError("no layer has an outline. Use thinner material or a larger model")
    wide, deep = widest, y + row + gap
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.write(f'<svg xmlns="http://www.w3.org/2000/svg" width="{wide:.3f}mm" height="{deep:.3f}mm" '
                f'viewBox="0 0 {wide:.3f} {deep:.3f}">\n<title>{len(cuts)} layers of {thickness:g} mm</title>\n'
                '<g id="cut" fill="none" stroke="#ff0000" stroke-width="0.1">\n' + "\n".join(cuts) + "\n</g>\n"
                '<g id="engrave" fill="none" stroke="#0000ff" stroke-width="0.1">\n' + "\n".join(marks) + "\n</g>\n</svg>\n")
    return {"width": round(wide, 3), "height": round(deep, 3), "layers": len(cuts), "outlines": pieces,
            "empty_layers": empty, "model_height": round(float(mesh.extents[axis]), 3)}
