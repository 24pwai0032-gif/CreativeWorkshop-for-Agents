"""Join photos that are sharp at different distances into one that is sharp everywhere."""
import os

import cv2
import numpy as np

import photos

SMALLEST = 16           # pixels of the coarsest layer
FOUND = 25              # matching points that an alignment needs


class Unsuitable(ValueError):
    """Pictures, but not a focus series."""


def _points(picture):
    share = min(1.0, 1600 / max(picture.shape[:2]))
    gray = cv2.cvtColor(cv2.resize(picture, None, fx=share, fy=share, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    keys, marks = cv2.SIFT_create(4000, contrastThreshold=0.01).detectAndCompute(gray, None)
    return (np.float32([key.pt for key in keys]) + 0.5) / share - 0.5 if keys else np.empty((0, 2), np.float32), marks


def _steadied(pictures):
    """Focusing makes a lens zoom a little and a hand moves. Lay every photo over the middle one, and say what they share."""
    middle, height, width = len(pictures) // 2, *pictures[0].shape[:2]
    base, marks = _points(pictures[middle])
    result, shared = list(pictures), np.full((height, width), 255, np.uint8)
    for n, picture in enumerate(pictures):
        if n == middle:
            continue
        own, other = _points(picture)
        turn = None
        if marks is not None and other is not None and min(len(marks), len(other)) >= 2:
            pairs = cv2.BFMatcher().knnMatch(other, marks, k=2)
            good = [two[0] for two in pairs if len(two) == 2 and two[0].distance < 0.75 * two[1].distance]
            if len(good) >= FOUND:
                turn, kept = cv2.estimateAffinePartial2D(np.float32([own[m.queryIdx] for m in good]),
                                                         np.float32([base[m.trainIdx] for m in good]),
                                                         method=cv2.RANSAC, ransacReprojThreshold=2.0)
                if kept is None or kept.sum() < FOUND:
                    turn = None
        if turn is None:
            raise Unsuitable(f"photo {n + 1} does not show the same view as the others, or shares no sharp part with them. "
                             "Leave it out, add photos focused in between, or turn align off for a tripod")
        corners = np.float32([[0, 0], [width, 0], [0, height], [width, height]])
        moved = float(np.abs(corners @ turn[:, :2].T + turn[:, 2] - corners).max())
        if moved > 0.2 * max(width, height):
            raise Unsuitable(f"photo {n + 1} was taken from another place: it is moved by {moved:.0f} pixels")
        if moved < 0.75:        # a tripod: moving by a part of a pixel would only soften the photo
            continue
        result[n] = cv2.warpAffine(picture, turn, (width, height), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)
        shared &= cv2.warpAffine(np.full((height, width), 255, np.uint8), turn, (width, height), flags=cv2.INTER_NEAREST)
    return result, shared


def _trim(shared):
    """The part of the picture that every photo covers. They are only moved a little, so its edges are nearly straight."""
    top, left, (bottom, right) = 0, 0, shared.shape
    while top < bottom and left < right:
        part = shared[top:bottom, left:right] == 0
        sides = [part[0].mean(), part[-1].mean(), part[:, 0].mean(), part[:, -1].mean()]
        worst = int(np.argmax(sides))
        if sides[worst] == 0:
            break
        top, bottom, left, right = top + (worst == 0), bottom - (worst == 1), left + (worst == 2), right - (worst == 3)
    return top, bottom, left, right


def _layers(picture, depth):
    """Fine detail first, then coarser and coarser, and what is left at the end."""
    found, now = [], picture
    for _ in range(depth):
        less = cv2.pyrDown(now)
        found.append(now - cv2.pyrUp(less, dstsize=now.shape[1::-1]))
        now = less
    return found, now


def stack(paths, settings, out_dir):
    read = [photos.read(path) for path in paths]
    pictures, icc = [picture for picture, _ in read], read[0][1]
    if len({picture.shape for picture in pictures}) > 1:
        raise Unsuitable("the photos have different sizes: "
                         + ", ".join(sorted({f"{p.shape[1]}x{p.shape[0]}" for p in pictures})))
    box = (0, pictures[0].shape[0], 0, pictures[0].shape[1])
    if settings.get("align", True):
        pictures, shared = _steadied(pictures)
        box = _trim(shared)
        if box[1] - box[0] < 32 or box[3] - box[2] < 32:
            raise Unsuitable("the photos share too little of the view")
    height, width = pictures[0].shape[:2]
    depth = max(1, int(np.log2(max(min(height, width) / SMALLEST, 2))))
    calm = max(1, int(settings.get("smooth", 2)))
    best, power, rest, sharpest = None, None, None, None
    # One photo at a time, so that thirty large ones need no more memory than two.
    for n, picture in enumerate(pictures):
        layers, last = _layers(picture.astype(np.float32), depth)
        strong = []
        for layer in layers:
            energy = np.square(layer).sum(axis=2)
            strong.append(cv2.GaussianBlur(energy, (0, 0), calm))
        if best is None:
            best, power, rest = layers, strong, last / len(pictures)
            sharpest = np.zeros((height, width), np.uint8)
            continue
        rest = rest + last / len(pictures)
        sharpest[strong[0] > power[0]] = min(n, 255)
        for i, (layer, energy) in enumerate(zip(layers, strong)):
            wins = energy > power[i]
            best[i][wins] = layer[wins]
            power[i] = np.maximum(power[i], energy)
    result = rest
    for layer in reversed(best):
        result = cv2.pyrUp(result, dstsize=layer.shape[1::-1]) + layer
    # Detail never gets brighter or darker than any of the photos, which would draw halos around edges.
    low, high = pictures[0], pictures[0]
    for picture in pictures[1:]:
        low, high = np.minimum(low, picture), np.maximum(high, picture)
    around = np.ones((3, 3), np.uint8)
    result = np.clip(result, cv2.erode(low, around), cv2.dilate(high, around))
    top, bottom, left, right = box
    result = np.rint(result[top:bottom, left:right]).astype(np.uint8)
    used = np.bincount(sharpest[top:bottom, left:right].ravel(), minlength=len(pictures))[:len(pictures)]
    path = os.path.join(out_dir, "focus-stack.png")
    photos.write(path, result, icc)
    return {"path": path, "format": "png", "props": {
        "width": right - left, "height": bottom - top, "photos": len(pictures),
        "sharpest_share": [round(float(count) / max(used.sum(), 1), 3) for count in used]}}
