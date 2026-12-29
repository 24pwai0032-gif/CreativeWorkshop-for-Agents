"""Image loading, bit depth and built-in font checks shared by the Pillow tools."""
from PIL import ExifTags, Image, ImageFont


def _resolution(image):
    """The pixels per inch across and down of a picture as it is shown, or None when the file does not say.

    Ask before the pixels load: Pillow turns a TIFF then, and drops the tag that says so.
    """
    try:
        across, down = (float(n) for n in image.info["dpi"])
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        return None
    if not (1 < across < 65536 and 1 < down < 65536):       # 0 or 1 stands for "unknown" in many files
        return None
    return (down, across) if image.getexif().get(ExifTags.Base.Orientation, 1) in (5, 6, 7, 8) else (across, down)


def _several_frames(image):
    """Whether using only the first picture would lose a frame, a page or a view.

    Phones and cameras add previews, depth maps and gain maps to a photo. Pillow calls such a JPEG an MPO, but so it
    does the two views of a stereo photo. An extra picture is only a companion of the photo if the file calls it a
    preview, or says nothing about it and it is smaller than the photo on both sides. When in doubt, it is a view.
    """
    if getattr(image, "n_frames", 1) == 1:
        return False
    if image.format != "MPO":
        return True
    width, height = image.size
    kinds = [entry["Attribute"]["MPType"] for entry in image.mpinfo.get(0xB002, ())]
    try:
        for n in range(1, image.n_frames):
            image.seek(n)
            smaller = image.width < width and image.height < height
            kind = kinds[n] if n < len(kinds) else "Unknown"
            if not (kind.startswith("Large Thumbnail") or kind == "Undefined" and smaller):
                return True
        return False
    finally:
        image.seek(0)


def _open(ref, *, require_single_frame=False):
    with Image.open(ref["path"]) as im:
        if require_single_frame and _several_frames(im):
            raise ValueError("This operation requires a single-frame image to avoid losing pages, frames or views")
        fmt = im.format
        info = dict(im.info)
        # After loading, Pillow exposes 16-bit color PNGs as ordinary 8-bit RGB(A).
        info["png_depth_loss"] = fmt == "PNG" and any(
            tile.args in ("RGB;16B", "RGBA;16B", "LA;16B") for tile in im.tile)
        info["resolution"] = _resolution(im)
        im.load()
        copied = im.copy()
        copied.format = fmt
        copied.info.update(info)
        return copied


def _to_8bit(image):
    """Scale 16-bit grays to 8-bit; Pillow's own convert() clips them to white."""
    if not image.mode.startswith("I;16"):
        return image
    samples = image.convert("I")
    transparent = samples.info.pop("transparency", None)
    image = samples.point(lambda value: (value + 128) / 257).convert("L")
    if transparent is not None:
        alpha = [255] * 65536
        alpha[transparent] = 0
        image.putalpha(samples.point(alpha, "L"))
    return image


def _text_font(size, text):
    """The built-in font, once it is known to draw the whole text: it shows a crossed box for what it lacks."""
    font = ImageFont.load_default(size=size)

    def drawn(char):
        mask = font.getmask(char)
        return mask.size, bytes(mask)

    box = drawn("\uffff")
    missing = "".join(c for c in dict.fromkeys(text) if c != "\n" and drawn(c) == box)
    if missing:
        raise ValueError(f"the built-in font cannot draw these characters: {missing[:20]!r}. "
                         "Use unaccented letters, digits and basic punctuation")
    return font
