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


def _open(ref, *, require_single_frame=False):
    with Image.open(ref["path"]) as im:
        if require_single_frame and getattr(im, "n_frames", 1) > 1:
            raise ValueError("This operation requires a single-frame image to avoid losing pages or frames")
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


def _float_to_16bit(image):
    """Turn 32-bit float grays, which PNG and most operations cannot handle, into 16-bit ones.

    Float pictures run from 0 to 1. A little more than 1 is a highlight. Some programs store 8-bit or 16-bit numbers
    as floats instead, which the highest value gives away.
    """
    low, high = image.getextrema()
    if not (0 <= high <= 65535 and low > -65535):    # also when they are not numbers
        raise ValueError("this picture's float values are outside of what a picture can hold. "
                         "Save it with values from 0 to 1, or as a 16-bit TIFF")
    full = 65535 if high <= 2 else 257 if high <= 255 else 1
    return image.point(lambda value: value * full + 0.5).convert("I").convert("I;16")


def _to_8bit(image):
    """Scale 16-bit grays to 8-bit; Pillow's own convert() clips them to white."""
    if image.mode == "F":
        image = _float_to_16bit(image)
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
