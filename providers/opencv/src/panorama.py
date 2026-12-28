"""Join overlapping photos into one wide picture with OpenCV's stitching pipeline."""
import os

import cv2
import numpy as np

import photos

KINDS = {"view": cv2.Stitcher_PANORAMA, "flat": cv2.Stitcher_SCANS}


class Unsuitable(ValueError):
    """Readable photos that do not form one picture."""


def inner_box(mask):
    """(left, top, right, bottom) of the largest upright rectangle without empty corners."""
    heights, best, box = np.zeros(mask.shape[1] + 1, int), 0, (0, 0, mask.shape[1], mask.shape[0])
    for y, row in enumerate(mask):
        heights[:-1] = np.where(row, heights[:-1] + 1, 0)
        stack = []
        for x, height in enumerate(heights.tolist()):
            start = x
            while stack and stack[-1][1] >= height:
                start, tall = stack.pop()
                if tall * (x - start) > best:
                    best, box = tall * (x - start), (start, y + 1 - tall, x, y + 1)
            stack.append((start, height))
    return box


def _crop(picture, mask):
    """Find the rectangle on a small copy, then step inwards so that no empty pixel is left at full size."""
    small = max(1, max(mask.shape) / 700)
    size = (max(1, int(mask.shape[1] / small)), max(1, int(mask.shape[0] / small)))
    # INTER_AREA averages, so a cell counts only when every pixel under it is filled
    filled = cv2.resize(mask.astype(np.float32), size, interpolation=cv2.INTER_AREA) > 0.999
    left, top, right, bottom = inner_box(filled)
    across, down = mask.shape[1] / size[0], mask.shape[0] / size[1]
    left, right = int(np.ceil(left * across)), int(right * across)
    top, bottom = int(np.ceil(top * down)), int(bottom * down)
    return picture[top:bottom, left:right]


def stitch(paths, settings, out_dir):
    if len(paths) < 2:
        raise Unsuitable("a panorama needs at least two photos")
    loaded = [photos.read(path) for path in paths]
    pictures = [picture for picture, _ in loaded]
    cv2.setRNGSeed(0)           # matching draws random samples; the same photos must give the same picture
    stitcher = cv2.Stitcher_create(KINDS[str(settings.get("kind", "view"))])
    status = stitcher.estimateTransform(pictures)
    if status == cv2.Stitcher_ERR_NEED_MORE_IMGS:
        raise Unsuitable("the photos do not share enough of the same view to be joined")
    if status != cv2.Stitcher_OK:
        raise Unsuitable("the photos overlap, but they do not line up into one picture")
    used = {int(n) for n in np.ravel(stitcher.component())}
    left_out = [os.path.basename(path) for n, path in enumerate(paths) if n not in used]
    if left_out:                # OpenCV joins the largest group that fits and says nothing about the rest
        raise Unsuitable(f"these photos do not overlap with the others: {', '.join(left_out)}")
    status, joined = stitcher.composePanorama(pictures)
    if status != cv2.Stitcher_OK:
        raise Unsuitable("the photos overlap, but they do not line up into one picture")
    edges = str(settings.get("edges", "crop"))
    if edges != "black":
        # White sheets joined the same way show which pixels a photo covers; the blending darkens the rim of the rest.
        status, sheet = stitcher.composePanorama([np.full_like(picture, 255) for picture in pictures])
        if status != cv2.Stitcher_OK or sheet.shape != joined.shape:
            raise Unsuitable("the photos overlap, but they do not line up into one picture")
        mask = sheet.min(axis=2) > 250
    if edges == "crop":
        joined = _crop(joined, mask)
    elif edges == "transparent":
        joined = np.dstack([joined, np.where(mask, 255, 0).astype(np.uint8)])
    out = os.path.join(out_dir, "panorama.png")
    profiles = {icc for _, icc in loaded}
    photos.write(out, joined, profiles.pop() if len(profiles) == 1 else None)
    return {"path": out, "format": "png", "props": {"width": joined.shape[1], "height": joined.shape[0],
                                                    "photos": len(paths), "format": "png"}}
