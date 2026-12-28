"""Group the photos of a ZIP that show the same thing, also after resizing, saving again or a change of format."""
import hashlib
import io
import os
import zipfile

import imagehash
import numpy as np
from PIL import Image

NAMES = (".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp", ".gif", ".avif")
COLORS = 24         # average difference of the small copies, out of 255: one shirt in red and in blue is two pictures


def _photos(archive):
    """The pictures in a ZIP, without the hidden files that computers add."""
    for item in archive.infolist():
        name = item.filename.replace("\\", "/")
        parts = name.split("/")
        if item.is_dir() or "__MACOSX" in parts or parts[-1].startswith("."):
            continue
        yield item, name


def _look(data, prepare):
    """What is needed to compare a picture: its size, shape of light and dark, and colours."""
    with Image.open(io.BytesIO(data)) as image:
        frames = getattr(image, "n_frames", 1)
        image = prepare(image)
        prints = np.concatenate([np.asarray(find(image).hash).ravel() for find in (imagehash.phash, imagehash.dhash)])
        colors = np.asarray(image.convert("RGB").resize((8, 8), Image.Resampling.BOX), np.int16)
        return image.size, prints, colors, frames


def find(source, settings, out_dir, prepare):
    limit = {"strict": 6, "normal": 14, "loose": 24}[str(settings.get("likeness", "normal"))]      # of 128 bits
    photos, skipped = [], []
    with zipfile.ZipFile(source) as archive:
        for item, name in _photos(archive):
            if not name.lower().endswith(NAMES):
                skipped.append({"file": name, "reason": "not a picture"})
                continue
            try:
                data = archive.read(item)
                size, prints, colors, frames = _look(data, prepare)
            except (OSError, ValueError, SyntaxError, RuntimeError, zipfile.BadZipFile, Image.DecompressionBombError):
                skipped.append({"file": name, "reason": "cannot be read"})
                continue
            photos.append({"file": name, "width": size[0], "height": size[1], "bytes": len(data), "item": item,
                           "frames": frames, "sum": hashlib.sha256(data).digest(), "prints": prints, "colors": colors})
        if not photos:
            raise ValueError("the ZIP holds no pictures that can be read")
        # The best copy leads its group: most pixels, then the biggest file, then the first name. Everything is
        # compared with the leader only, so a row of slightly different photos does not melt into one group.
        photos.sort(key=lambda p: (-p["width"] * p["height"], -p["bytes"], p["file"]))
        groups = []
        for photo in photos:
            for group in groups:
                best = group[0]
                same = photo["sum"] == best["sum"]
                shape = photo["width"] * best["height"] / (photo["height"] * best["width"])
                if same or (photo["frames"] == best["frames"] and 0.97 < shape < 1.03
                            and np.count_nonzero(photo["prints"] != best["prints"]) <= limit
                            and np.abs(photo["colors"] - best["colors"]).mean() <= COLORS):
                    group.append(photo)
                    break
            else:
                groups.append([photo])
        keep = sorted((group[0] for group in groups), key=lambda p: p["file"])
        unique = os.path.join(out_dir, "unique.zip")
        with zipfile.ZipFile(unique, "w", zipfile.ZIP_STORED) as made:
            for photo in keep:
                made.writestr(zipfile.ZipInfo(photo["file"], (1980, 1, 1, 0, 0, 0)), archive.read(photo["item"]))

    def entry(photo, best):
        exact = photo["sum"] == best["sum"]
        return {**{key: photo[key] for key in ("file", "width", "height", "bytes")}, "exact": exact}

    listed = [{"keep": group[0]["file"], "copies": [entry(photo, group[0]) for photo in group[1:]]}
              for group in sorted(groups, key=lambda g: g[0]["file"]) if len(group) > 1]
    copies = [photo for group in groups for photo in group[1:]]
    report = {"photos": len(photos), "unique": len(groups), "copies": len(copies),
              "bytes_saved": sum(photo["bytes"] for photo in copies), "groups": listed, "skipped": skipped}
    return report, unique
