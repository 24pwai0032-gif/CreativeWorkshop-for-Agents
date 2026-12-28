"""Take a model apart into the pieces that do not touch each other."""
import json
import os
import tempfile
import zipfile

import numpy as np
from trimesh import graph

MOST = 500
STAMP = (2020, 1, 1, 0, 0, 0)


def _inside(point, triangles):
    """Whether a point lies within a closed surface: a line from it crosses the surface an odd number of times."""
    way = np.array([0.5773, 0.2113, 0.7887])        # along no axis, so it does not run inside a wall
    one, two = triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    side = np.cross(way, two)
    size = np.einsum("ij,ij->i", one, side)
    with np.errstate(divide="ignore", invalid="ignore"):
        away = point - triangles[:, 0]
        u = np.einsum("ij,ij->i", away, side) / size
        turned = np.cross(away, one)
        v = turned @ way / size
        far = np.einsum("ij,ij->i", two, turned) / size
        hits = (u >= 0) & (v >= 0) & (u + v <= 1) & (far > 0)
    return int(hits.sum()) % 2 == 1


def find(shape):
    """The pieces as lists of faces. A cavity is a loose surface as well, but belongs to the piece around it."""
    pieces = graph.connected_components(shape.face_adjacency, nodes=np.arange(len(shape.faces)), min_len=1)
    # A flap can touch along a corner only, so neighbours also count when they share a point.
    group = np.empty(len(shape.faces), int)
    for number, faces in enumerate(pieces):
        group[faces] = number
    first = np.full(len(shape.vertices), -1)
    first[shape.faces.ravel()] = np.repeat(group, 3)
    links = np.column_stack([np.repeat(group, 3), first[shape.faces.ravel()]])
    joined = graph.connected_components(links, nodes=np.arange(len(pieces)), min_len=1)
    pieces = [np.sort(np.concatenate([pieces[n] for n in numbers])) for numbers in joined]
    triangles = shape.triangles
    volume = [float(np.einsum("ij,ij->", triangles[f][:, 0], np.cross(triangles[f][:, 1], triangles[f][:, 2]))) / 6
              for f in pieces]
    facing = np.sign(sum(volume)) or 1
    solids = [n for n in range(len(pieces)) if volume[n] * facing >= 0]
    whole = {n: [pieces[n]] for n in solids}
    for n in set(range(len(pieces))) - set(solids):
        point = triangles[pieces[n][0]].mean(axis=0)
        around = [m for m in solids if abs(volume[m]) > abs(volume[n]) and _inside(point, triangles[pieces[m]])]
        if around:
            whole[min(around, key=lambda m: abs(volume[m]))].append(pieces[n])
        else:
            whole[n] = [pieces[n]]           # a piece that is only written inside out
    return [np.sort(np.concatenate(faces)) for faces in whole.values()]


def write(mesh, shape, s, out, export):
    fmt, smallest, place = str(s.get("format", "stl")), float(s.get("smallest", 1)), str(s.get("place", "keep"))
    pieces = find(shape)
    sizes = np.array([np.linalg.norm(np.ptp(shape.triangles[faces].reshape(-1, 3), axis=0)) for faces in pieces])
    order = sorted(range(len(pieces)), key=lambda n: (-round(float(sizes[n]), 6), int(pieces[n][0])))
    kept = [n for n in order if sizes[n] >= sizes.max() * smallest / 100]
    if len(kept) > MOST:
        raise ValueError(f"the model falls into {len(kept)} pieces, and {MOST} is the most. Raise smallest to leave out "
                         "the crumbs, or run 3d.mesh.repair first if its triangles are not joined")
    up, rows = 2 if fmt in ("stl", "3mf", "ply") else 1, []
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as archive, tempfile.TemporaryDirectory() as work:
        for number, n in enumerate(kept, 1):
            part = mesh.submesh([pieces[n]], append=True, repair=False)
            low, high = part.bounds
            if place == "ground":        # centred, and standing on the floor
                move = -(low + high) / 2
                move[up] = -low[up]
                part.apply_translation(move)
            made = export(part, work, fmt)["mesh"]
            name = f"part-{number:02d}.{fmt}"
            with open(made["path"], "rb") as f:
                archive.writestr(zipfile.ZipInfo(name, date_time=STAMP), f.read(), zipfile.ZIP_DEFLATED)
            os.remove(made["path"])
            rows.append({"file": name, "faces": len(pieces[n]), "size": [round(float(x), 4) for x in high - low],
                         "center": [round(float(x), 4) for x in (low + high) / 2], "closed": made["props"]["watertight"]})
        report = json.dumps({"parts": rows, "left_out": len(pieces) - len(kept)}, indent=2)
        archive.writestr(zipfile.ZipInfo("manifest.json", date_time=STAMP), report, zipfile.ZIP_DEFLATED)
    return {"count": len(kept), "left_out": len(pieces) - len(kept), "bytes": os.path.getsize(out)}
