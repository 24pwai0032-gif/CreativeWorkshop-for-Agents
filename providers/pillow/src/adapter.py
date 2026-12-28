"""Pillow provider: speaks provider-protocol@1 (JSON-RPC 2.0, one JSON object per line on stdio).

This file is the whole adapter. It knows Pillow and the protocol; it knows nothing about
the rest of CreativeWorkshop.
"""
import codecs
import io
import json
import math
import os
import re
import struct
import sys
import tempfile
import unicodedata
import zipfile
from pathlib import PurePosixPath, PureWindowsPath

import PIL
from PIL import (
    ExifTags,
    Image,
    ImageChops,
    ImageCms,
    ImageColor,
    ImageDraw,
    ImageEnhance,
    ImageFilter,
    ImageFont,
    ImageOps,
    ImageStat,
)

PROVIDER = "pillow"


# ---------------------------------------------------------------- helpers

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


def _has_alpha(image):
    return image.has_transparency_data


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


def _to_rgb(image):
    """Expand palette, 1-bit and CMYK pixels, which many operations and PNG cannot handle."""
    if image.mode in ("P", "PA"):
        return image.convert("RGBA" if _has_alpha(image) else "RGB")
    if image.mode == "1" and not _has_alpha(image):
        return image.convert("L")
    if image.mode != "CMYK":
        return image
    result = _convert_to_srgb_losslessly(image)
    if result.mode == "CMYK":  # no usable profile
        result = result.convert("RGB")
    result.info.pop("icc_profile", None)
    return result


def _props(image, fmt):
    return {"width": image.width, "height": image.height, "mode": image.mode,
            "has_alpha": _has_alpha(image), "format": fmt}


def _for_export(image, fmt):
    if fmt == "webp" and image.mode == "RGB" and _has_alpha(image):
        return image.convert("RGBA")
    if fmt != "jpeg":
        return image
    # JPEG has no transparency, so lay transparent pixels on white.
    if _has_alpha(image):
        background = Image.new("RGB", image.size, (255, 255, 255))
        rgba = image.convert("RGBA")
        background.paste(rgba, mask=rgba.getchannel("A"))
        return background
    if image.mode not in ("RGB", "L"):
        return image.convert("RGB")
    return image


def _rgb_profile(image):
    """The embedded RGB colour profile, unless the pixels are no longer the RGB it describes."""
    profile = image.info.get("icc_profile")
    return profile if profile and profile[16:20] == b"RGB " and image.mode in ("P", "RGB", "RGBA") else None


def _profile_options(image, fmt):
    """Pillow embeds the profile in PNG and TIFF by itself, but only on request in JPEG and WebP."""
    profile = _rgb_profile(image) if fmt in ("jpeg", "webp") else None
    return {"icc_profile": profile} if profile else {}


def _save(image, output_dir, fmt="png", quality=90, name="image", resolution=None):
    path = os.path.join(output_dir, f"{name}.{'jpg' if fmt == 'jpeg' else fmt}")
    options = _profile_options(image, fmt)
    image = _for_export(image, fmt)
    if fmt in ("jpeg", "webp"):
        options["quality"] = quality
    if resolution and fmt != "webp":        # WebP has no place for it
        options["dpi"] = resolution
    image.save(path, fmt.upper(), **options)
    return {"path": path, "format": fmt, "props": _props(image, fmt)}


def _on_color(image, operation):
    """Apply an RGB/L-only operation while keeping any transparency."""
    if _has_alpha(image):
        rgba = image.convert("RGBA")
        alpha = rgba.getchannel("A")
        result = operation(rgba.convert("RGB")).convert("RGBA")
        result.putalpha(alpha)
        return result
    if image.mode not in ("RGB", "L"):
        image = image.convert("RGB")
    return operation(image)


def _on_rgb(image, operation):
    """Apply an RGB-only operation while preserving alpha if present."""
    if _has_alpha(image):
        rgba = image.convert("RGBA")
        alpha = rgba.getchannel("A")
        result = operation(rgba.convert("RGB")).convert("RGBA")
        result.putalpha(alpha)
        return result
    return operation(image.convert("RGB"))


def _parse_color(value, default=(255, 255, 255, 255)):
    if not value:
        return default
    raw = str(value).strip().lower()
    if raw == "transparent":
        return (0, 0, 0, 0)
    rgb = ImageColor.getrgb(raw)
    if len(rgb) == 3:
        return (rgb[0], rgb[1], rgb[2], 255)
    return rgb


def _apply_channel_lut(rgb_image, lut, channel="all"):
    if channel == "all":
        return rgb_image.point(lut * 3)
    bands = list(rgb_image.split())
    idx = {"red": 0, "green": 1, "blue": 2}[channel]
    bands[idx] = bands[idx].point(lut)
    return Image.merge("RGB", bands)


# ---------------------------------------------------------------- geometry

def scale(image, s):
    size = (max(1, round(image.width * s["factor"])), max(1, round(image.height * s["factor"])))
    return image.resize(size, Image.Resampling.LANCZOS)


def resize(image, s):
    width = s["width"]
    height = s.get("height") or max(1, round(image.height * width / image.width))
    return image.resize((width, height), Image.Resampling.LANCZOS)


def rotate(image, s):
    # Pillow's bicubic rotation samples 16-bit modes as individual bytes.
    gray16 = image.mode.startswith("I;16")
    if gray16:
        image = image.convert("I")
    result = image.rotate(s["degrees"], resample=Image.Resampling.BICUBIC, expand=s["expand"])
    return result.convert("I;16") if gray16 else result


GRAVITY = {
    "center": (0.5, 0.5), "top": (0.5, 0.0), "bottom": (0.5, 1.0),
    "left": (0.0, 0.5), "right": (1.0, 0.5),
    "top-left": (0.0, 0.0), "top-right": (1.0, 0.0),
    "bottom-left": (0.0, 1.0), "bottom-right": (1.0, 1.0),
}


def crop(image, s):
    width, height = image.size
    if s.get("box"):
        try:
            x, y, w, h = (int(part) for part in str(s["box"]).split(","))
        except ValueError:
            raise ValueError("box must be four whole numbers: x,y,width,height") from None
        left, top = max(0, min(x, width)), max(0, min(y, height))
        right, bottom = max(0, min(x + w, width)), max(0, min(y + h, height))
        if right <= left or bottom <= top:
            raise ValueError(f"box {s['box']!r} does not overlap the {width}x{height} image")
        return image.crop((left, top, right, bottom))
    ratio = float(s.get("aspect", 1))
    if ratio <= 0:
        raise ValueError("aspect must be positive, such as 1 for a square")
    if width / height > ratio:
        w, h = max(1, round(height * ratio)), height
    else:
        w, h = width, max(1, round(width / ratio))
    gx, gy = GRAVITY[s.get("gravity", "center")]
    left, top = round((width - w) * gx), round((height - h) * gy)
    return image.crop((left, top, left + w, top + h))


def flip(image, s):
    return ImageOps.mirror(image) if s.get("direction", "horizontal") == "horizontal" else ImageOps.flip(image)


def _border_mask(image, tolerance):
    rgb = _to_8bit(image).convert("RGB")
    border = Image.new("RGB", rgb.size, rgb.getpixel((0, 0)))
    red, green, blue = ImageChops.difference(rgb, border).split()
    return ImageChops.lighter(ImageChops.lighter(red, green), blue).point(
        lambda d: 255 if d > tolerance else 0)


def trim(image, s):
    tolerance = s.get("tolerance", 0)
    if _has_alpha(image):
        alpha = image.convert("RGBA").getchannel("A")
        # A fully opaque alpha channel has no margins to trim by, so fall
        # back to the border colour. Most PNGs are opaque RGBA.
        if alpha.getextrema()[0] > tolerance:
            mask = _border_mask(image, tolerance)
        else:
            mask = alpha.point(lambda a: 255 if a > tolerance else 0)
    else:
        mask = _border_mask(image, tolerance)
    box = mask.getbbox()
    return image.crop(box) if box else image.copy()


def auto_orient(image, s):
    return ImageOps.exif_transpose(image)


def pad(image, s):
    w, h = image.size
    target_w = int(s.get("width") or 0)
    target_h = int(s.get("height") or 0)
    aspect_str = (s.get("aspect") or "").strip()
    padding = int(s.get("padding", 24))
    if aspect_str:
        try:
            if ":" in aspect_str:
                aw, ah = (float(p) for p in aspect_str.split(":", 1))
                ratio = aw / ah
            else:
                ratio = float(aspect_str)
            if not math.isfinite(ratio) or ratio <= 0:
                raise ValueError
        except (ValueError, ZeroDivisionError, OverflowError):
            raise ValueError(f"invalid aspect ratio {aspect_str!r}; use e.g. 1:1 or 16:9") from None
        if w / h > ratio:
            target_w, target_h = w, max(h, round(w / ratio))
        else:
            target_w, target_h = max(w, round(h * ratio)), h
    elif target_w or target_h:
        target_w = max(w, target_w or w)
        target_h = max(h, target_h or h)
    else:
        target_w, target_h = w + padding * 2, h + padding * 2
    rgba_color = _parse_color(s.get("color", "#ffffff"))
    use_alpha = rgba_color[3] < 255 or _has_alpha(image)
    canvas = Image.new("RGBA" if use_alpha else "RGB", (target_w, target_h),
                       rgba_color if use_alpha else rgba_color[:3])
    paste_x, paste_y = (target_w - w) // 2, (target_h - h) // 2
    if use_alpha:
        canvas.alpha_composite(image.convert("RGBA"), (paste_x, paste_y))
    else:
        canvas.paste(image.convert("RGB"), (paste_x, paste_y))
    return canvas


# ---------------------------------------------------------------- adjustments

def invert(image, s):
    return _on_color(image, ImageOps.invert)


def grayscale(image, s):
    if _has_alpha(image):
        return image.convert("LA")
    return ImageOps.grayscale(image)


def posterize(image, s):
    return _on_color(image, lambda im: ImageOps.posterize(im, s["bits"]))


def _visible(image):
    """A mask of the pixels that can be seen, or None when all of them can."""
    if not _has_alpha(image):
        return None
    return image.convert("RGBA").getchannel("A").point(lambda a: 255 if a else 0)


def _visible_stat(image, rgb):
    """Statistics for visible pixels, or None if there are no samples."""
    mask = _visible(image)
    if mask is not None and mask.getbbox() is None:
        return None
    return ImageStat.Stat(rgb, mask)


def auto_enhance(image, s):
    mode = s.get("mode", "autocontrast")
    cutoff = float(s.get("cutoff", 1))
    if mode == "equalize":
        return _on_color(image, lambda im: ImageOps.equalize(im, mask=_visible(image)))
    return _on_color(image, lambda im: ImageOps.autocontrast(im, cutoff=cutoff, mask=_visible(image)))


def brightness_contrast(image, s):
    brightness = float(s.get("brightness", 1.0))
    contrast = float(s.get("contrast", 1.0))

    def _op(im):
        if brightness != 1.0:
            im = ImageEnhance.Brightness(im).enhance(brightness)
        if contrast != 1.0:
            # Contrast turns around the average brightness. Hidden pixels must not move it.
            stat = _visible_stat(image, im.convert("L"))
            middle = int((stat.mean[0] if stat else 0) + 0.5)
            im = Image.blend(Image.new("L", im.size, middle).convert(im.mode), im, contrast)
        return im

    return _on_color(image, _op)


def curves(image, s):
    raw = str(s.get("points", "0:0,128:144,255:255"))
    pts = []
    for token in raw.split(","):
        token = token.strip()
        if not token:
            continue
        try:
            x_s, y_s = token.split(":", 1)
            pts.append((max(0, min(255, int(round(float(x_s))))),
                        max(0, min(255, int(round(float(y_s)))))))
        except ValueError:
            raise ValueError(f"invalid curve point {token!r}; expected input:output pairs like 0:0,128:144,255:255") from None
    if len(pts) < 2:
        raise ValueError("curves requires at least two control points")
    pts.sort(key=lambda p: p[0])
    if pts[0][0] > 0:
        pts.insert(0, (0, pts[0][1]))
    if pts[-1][0] < 255:
        pts.append((255, pts[-1][1]))
    lut = [0] * 256
    for i in range(len(pts) - 1):
        x0, y0 = pts[i]
        x1, y1 = pts[i + 1]
        span = max(1, x1 - x0)
        for x in range(x0, x1 + 1):
            t = (x - x0) / span
            lut[x] = max(0, min(255, round(y0 + t * (y1 - y0))))
    channel = s.get("channel", "all")
    return _on_rgb(image, lambda rgb: _apply_channel_lut(rgb, lut, channel))


def hue_saturation(image, s):
    hue = float(s.get("hue", 0))
    saturation = float(s.get("saturation", 1.0))

    def _op(rgb):
        out = rgb
        if hue % 360 != 0:
            shift = round((hue / 360.0) * 255) % 256
            h_ch, s_ch, v_ch = out.convert("HSV").split()
            h_ch = h_ch.point(lambda v: (v + shift) % 256)
            out = Image.merge("HSV", (h_ch, s_ch, v_ch)).convert("RGB")
        if saturation != 1.0:
            out = ImageEnhance.Color(out).enhance(saturation)
        return out

    return _on_rgb(image, _op)


def levels(image, s):
    black = int(s.get("black", 0))
    white = int(s.get("white", 255))
    if white <= black:
        raise ValueError("white point must be greater than black point")
    gamma = float(s.get("gamma", 1.0))
    inv_gamma = 1.0 / gamma
    span = white - black
    lut = []
    for v in range(256):
        norm = max(0.0, min(1.0, (v - black) / span))
        lut.append(max(0, min(255, round((norm ** inv_gamma) * 255))))
    channel = s.get("channel", "all")
    return _on_rgb(image, lambda rgb: _apply_channel_lut(rgb, lut, channel))


def _otsu_threshold(gray_image, mask=None):
    hist = gray_image.histogram(mask)[:256]
    total = sum(hist)
    if total == 0:
        return 128
    sum_total = sum(i * hist[i] for i in range(256))
    sum_bg, w_bg, best_var, best_t = 0.0, 0, -1.0, 128
    for t in range(256):
        w_bg += hist[t]
        if w_bg == 0:
            continue
        w_fg = total - w_bg
        if w_fg == 0:
            break
        sum_bg += t * hist[t]
        m_bg = sum_bg / w_bg
        m_fg = (sum_total - sum_bg) / w_fg
        var = w_bg * w_fg * (m_bg - m_fg) ** 2
        if var > best_var:
            best_var, best_t = var, t
    return best_t


def threshold(image, s):
    gray = image.convert("L")
    # Otsu returns the top of the darker class, so auto needs one past it;
    # otherwise that whole class lands on the white side.
    cutoff = _otsu_threshold(gray, _visible(image)) + 1 if s.get("auto") else int(s.get("level", 128))
    binary = gray.point(lambda v: 255 if v >= cutoff else 0)
    if _has_alpha(image):
        out = binary.convert("LA")
        out.putalpha(image.convert("RGBA").getchannel("A"))
        return out
    return binary


TINT_PRESETS = {
    "sepia": ("#2b1d0e", "#f6e7cb", "#8b6342"),
    "cyanotype": ("#0b2239", "#eef7ff", "#3b76a8"),
    "warm": ("#23140d", "#fff2df", "#b47042"),
    "cool": ("#101929", "#e9f3ff", "#557fa8"),
}


def tint(image, s):
    preset = s.get("preset", "sepia")
    if preset in TINT_PRESETS:
        black, white, mid = TINT_PRESETS[preset]
    else:
        black = s.get("black", "#2b1d0e")
        white = s.get("white", "#f6e7cb")
        mid = (s.get("mid") or "").strip() or None

    def _op(rgb):
        gray = ImageOps.grayscale(rgb)
        return ImageOps.colorize(gray, black=black, white=white, mid=mid)

    return _on_rgb(image, _op)


def white_balance(image, s):
    method = s.get("method", "gray-world")
    strength = float(s.get("strength", 1.0))

    def _op(rgb):
        stat = _visible_stat(image, rgb)
        if stat is None:
            return rgb
        if method == "white-patch":
            refs = [max(1.0, float(hi)) for _, hi in stat.extrema]
            target = max(refs)
        else:
            refs = [max(1.0, float(m)) for m in stat.mean]
            target = sum(refs) / 3.0
        gains = [1.0 + strength * ((target / r) - 1.0) for r in refs]
        bands = []
        for band, gain in zip(rgb.split(), gains):
            lut = [max(0, min(255, round(i * gain))) for i in range(256)]
            bands.append(band.point(lut))
        return Image.merge("RGB", bands)

    return _on_rgb(image, _op)


# ---------------------------------------------------------------- filters & colour

def blur(image, s):
    gaussian = ImageFilter.GaussianBlur(s["radius"])
    if not _has_alpha(image):
        return image.filter(gaussian)
    # Weight colours by opacity, or the hidden colour of transparent pixels bleeds into the edges.
    return image.convert("RGBA").convert("RGBa").filter(gaussian).convert("RGBA")


def sharpen(image, s):
    radius = float(s.get("radius", 2.0))
    unsharp = ImageFilter.UnsharpMask(radius=radius, percent=int(s.get("percent", 150)),
                                      threshold=int(s.get("threshold", 3)))
    if not _has_alpha(image):
        return image.filter(unsharp)
    # Continue the visible colours under transparent pixels, or their hidden colour outlines every edge.
    rgba, visible = image.convert("RGBA"), _visible(image)
    rgb = rgba.convert("RGB")
    if visible.getbbox() is None:
        return image.copy()
    nearby = rgba.convert("RGBa").filter(ImageFilter.GaussianBlur(radius)).convert("RGBA")
    # Far from the artwork too little is left of its colour to read, so fade to the average.
    average = Image.new("RGB", rgb.size, tuple(round(v) for v in ImageStat.Stat(rgb, visible).mean))
    under = Image.composite(nearby.convert("RGB"), average, nearby.getchannel("A").point(lambda a: min(255, a * 32)))
    result = Image.composite(Image.composite(rgb, under, visible).filter(unsharp), rgb, visible)
    result.putalpha(rgba.getchannel("A"))
    return result.convert("LA") if image.mode in ("L", "LA") else result


def pixelate(image, s):
    block = max(2, int(s.get("block_size", 12)))
    small = (max(1, image.width // block), max(1, image.height // block))
    if _has_alpha(image):
        image = image.convert("RGBA")  # averaged by visibility, so hidden colours stay hidden
    elif image.mode in ("P", "1"):     # these can only be sampled, not averaged
        image = image.convert("RGB" if image.mode == "P" else "L")
    return image.resize(small, Image.Resampling.BOX).resize(image.size, Image.Resampling.NEAREST)


def vignette(image, s):
    strength = float(s.get("strength", 0.5))
    radius = float(s.get("radius", 0.85))
    if strength <= 0:
        return image.copy()

    def _op(rgb):
        grad = Image.radial_gradient("L").resize(rgb.size, Image.Resampling.BILINEAR)
        # radial_gradient is 0 at center, 255 at edges -> build falloff mask
        start = max(0.0, min(0.99, radius * 0.55))

        def _curve(v):
            d = v / 255.0
            if d <= start:
                return 0
            t = min(1.0, (d - start) / max(0.01, 1.0 - start))
            return round((t * t) * strength * 255)

        mask = grad.point(_curve)
        dark = Image.new("RGB", rgb.size, (0, 0, 0))
        return Image.composite(dark, rgb, mask)

    return _on_rgb(image, _op)


INTENTS = {
    "perceptual": ImageCms.Intent.PERCEPTUAL,
    "relative": ImageCms.Intent.RELATIVE_COLORIMETRIC,
    "saturation": ImageCms.Intent.SATURATION,
    "absolute": ImageCms.Intent.ABSOLUTE_COLORIMETRIC,
}


def convert_profile(image, s):
    target_name = s.get("target", "srgb")
    intent = INTENTS[s.get("intent", "perceptual")]
    icc = image.info.get("icc_profile")
    src_profile = (ImageCms.ImageCmsProfile(io.BytesIO(icc)) if icc else
                   ImageCms.createProfile("LAB" if image.mode == "LAB" else "sRGB"))
    lab = target_name == "lab"
    dst_profile = ImageCms.createProfile("LAB" if lab else "sRGB")
    if _has_alpha(image):
        image = image.convert("RGBA")
        if lab and image.getchannel("A").getextrema()[0] < 255:
            raise ValueError("LAB cannot store transparency. Flatten the image first or choose sRGB.")
    elif image.mode != "LAB" and not (icc and image.mode in ("L", "CMYK")):
        image = image.convert("RGB")
    mode = "LAB" if lab else "RGBA" if image.mode == "RGBA" else "RGB"
    result = ImageCms.profileToProfile(image, src_profile, dst_profile, renderingIntent=intent, outputMode=mode)
    if result.info.get("icc_profile"):
        result.info["icc_profile"] = _undated_profile(result.info["icc_profile"])
    return result


def _undated_profile(profile):
    """A profile built here is stamped with the current time; give it one fixed date, 2000-01-01."""
    return profile[:24] + struct.pack(">6H", 2000, 1, 1, 0, 0, 0) + profile[36:]


# ---------------------------------------------------------------- composite & typeset

def _round_corners(image, radius):
    rgba = image.convert("RGBA")
    mask = Image.new("L", rgba.size, 255)
    across = min(2 * radius, *rgba.size)
    side = (across + 1) // 2
    # Pillow draws curves without smoothing. Draw one corner large and shrink it, so its edge has soft steps.
    fine = 8
    corner = Image.new("L", (side * fine, side * fine), 0)
    ImageDraw.Draw(corner).ellipse([0, 0, across * fine - 1, across * fine - 1], fill=255)
    corner = corner.reduce(fine)
    right, bottom = rgba.width - side, rgba.height - side
    for at, turned in (((0, 0), corner), ((right, 0), ImageOps.mirror(corner)),
                       ((0, bottom), ImageOps.flip(corner)), ((right, bottom), ImageOps.flip(ImageOps.mirror(corner)))):
        mask.paste(turned, at)
    rgba.putalpha(ImageChops.darker(rgba.getchannel("A"), mask))
    return rgba


def border(image, s):
    bw = int(s.get("width", 16))
    radius = int(s.get("radius", 0))
    rgba_color = _parse_color(s.get("color", "#ffffff"))
    src = image
    if radius > 0:
        src = _round_corners(src, radius)
    if bw <= 0:
        return src
    use_alpha = rgba_color[3] < 255 or _has_alpha(src)
    canvas = Image.new("RGBA" if use_alpha else "RGB", (src.width + bw * 2, src.height + bw * 2),
                       rgba_color if use_alpha else rgba_color[:3])
    if use_alpha:
        canvas.alpha_composite(src.convert("RGBA"), (bw, bw))
    else:
        canvas.paste(src.convert("RGB"), (bw, bw))
    return _round_corners(canvas, radius) if radius > 0 else canvas


def _plain_text(text):
    """Write tabs and other odd spaces as a space and drop invisible marks: the built-in font shows a box for them."""
    kept = []
    for char in text.replace("\r\n", "\n"):
        kind = unicodedata.category(char)
        if char == "\t" or kind == "Zs":
            char = " "
        elif char in "\r\v\f\x85" or kind in ("Zl", "Zp"):
            char = "\n"
        elif kind == "Cf" or "\ufe00" <= char <= "\ufe0f":  # the last ones only pick a style, as after an emoji
            char = ""
        kept.append(char)
    return "".join(kept)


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


def _wrap(text, font, width):
    """Break lines between words where they would be wider than this."""
    lines = []
    for line in text.split("\n"):
        words = line.split(" ")
        current = words[0]
        for word in words[1:]:
            if font.getlength(f"{current} {word}") <= width:
                current += " " + word
            else:
                lines.append(current)
                current = word
        lines.append(current)
    return "\n".join(lines)


def _fit_text(text, size, stroke, room, gx, angle=0):
    """Lay out text so that all of it shows: as asked if it fits, else on more lines, else smaller too."""
    draw = ImageDraw.Draw(Image.new("L", (1, 1)))
    _text_font(size, text)  # refuses what the font cannot draw
    cos, sin = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    longest = min(room[0] / cos, room[1] / sin if sin else math.inf)
    widths = [longest * part for part in ((1, 0.8, 0.6, 0.4) if angle else (1,))]  # slanted lines need more room
    asked = size
    while size >= min(6, asked):
        font = ImageFont.load_default(size=size)
        edge = max(1, round(stroke * size / asked)) if stroke else 0
        for lines in dict.fromkeys([text] + [_wrap(text, font, width - 2 * edge) for width in widths]):
            style = {"font": font, "stroke_width": edge}
            if lines != text:
                style["align"] = "left" if gx == 0 else "right" if gx == 1 else "center"
            box = draw.multiline_textbbox((0, 0), lines, **style)
            w, h = box[2] - box[0], box[3] - box[1]
            if w * cos + h * sin <= room[0] and w * sin + h * cos <= room[1]:
                return lines, style, tuple(round(v) for v in box)
        size = min(size - 1, int(size * 0.95))
    raise ValueError("the text is too long to be readable on this picture. Use a shorter text or a larger picture")


def _place(side, length, margin, gravity):
    """Where text or an overlay starts along one side. The margin gives way before it does."""
    return min(margin, max(0, side - length) // 2) + round(max(0, side - length - 2 * margin) * gravity)


def _text_room(side, margin):
    return max(side - 2 * margin, side // 2)


def composite_text(image, s):
    text = _plain_text(str(s.get("text", "Sample text")))
    size = int(s.get("size", 32))
    fill = _parse_color(s.get("color", "#ffffff"))
    stroke_w = int(s.get("stroke_width", 2))
    stroke_fill = _parse_color(s.get("stroke_color", "#000000"))
    margin = int(s.get("margin", 20))
    gx, gy = GRAVITY[s.get("position", "bottom")]

    base = image.convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    room = _text_room(base.width, margin), _text_room(base.height, margin)
    text, style, bbox = _fit_text(text, size, stroke_w, room, gx)
    x = _place(base.width, bbox[2] - bbox[0], margin, gx) - bbox[0]
    y = _place(base.height, bbox[3] - bbox[1], margin, gy) - bbox[1]
    draw.multiline_text((x, y), text, fill=fill, stroke_fill=stroke_fill if stroke_w else None, **style)
    out = Image.alpha_composite(base, overlay)
    return out if _has_alpha(image) else out.convert("RGB")


def watermark(image, s):
    text = _plain_text(str(s.get("text", "WATERMARK")))
    opacity = float(s.get("opacity", 0.35))
    size = int(s.get("size", 28))
    r, g, b, _ = _parse_color(s.get("color", "#ffffff"))
    fill = (r, g, b, max(1, min(255, round(opacity * 255))))
    placement = s.get("placement", "bottom-right")

    base = image.convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    if placement == "tiled":
        text, style, bbox = _fit_text(text, size, 0, base.size, 0.5, angle=30)
        gap = round(style["font"].size)
        tile = Image.new("RGBA", (max(1, bbox[2] - bbox[0]) + gap * 2, max(1, bbox[3] - bbox[1]) + gap * 2), (0, 0, 0, 0))
        ImageDraw.Draw(tile).multiline_text((gap - bbox[0], gap - bbox[1]), text, fill=fill, **style)
        tile = tile.rotate(30, expand=True, resample=Image.Resampling.BICUBIC)
        # Center a tile that is larger than the picture: its corners are empty.
        left, top = (min(0, side - length) // 2 for side, length in zip(base.size, tile.size))
        for y in range(top, base.height, tile.height):
            for x in range(left, base.width, tile.width):
                overlay.paste(tile, (x, y))
    else:
        margin = max(12, size // 2)
        gx, gy = GRAVITY[placement]
        room = _text_room(base.width, margin), _text_room(base.height, margin)
        text, style, bbox = _fit_text(text, size, 0, room, gx)
        x = _place(base.width, bbox[2] - bbox[0], margin, gx) - bbox[0]
        y = _place(base.height, bbox[3] - bbox[1], margin, gy) - bbox[1]
        draw.multiline_text((x, y), text, fill=fill, **style)

    out = Image.alpha_composite(base, overlay)
    return out if _has_alpha(image) else out.convert("RGB")


def _read_text(path):
    """The text of a file. PowerShell and Notepad also save UTF-16, and older programs Windows-1252."""
    with open(path, "rb") as f:
        data = f.read()
    if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return data.decode("utf-16")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("cp1252", "replace")


def typeset_text_image(text_path, s, output_dir):
    text = _plain_text(_read_text(text_path)).strip() or " "
    size = int(s.get("size", 36))
    fg = _parse_color(s.get("color", "#111111"))
    bg = _parse_color(s.get("background", "#ffffff"))
    pad_px = int(s.get("padding", 32))
    align = s.get("align", "left")

    font = _text_font(size, text)
    scratch = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
    # Center and right alignment report float extents; the canvas needs ints.
    bbox = tuple(round(v) for v in scratch.multiline_textbbox((0, 0), text, font=font, align=align))
    tw, th = max(1, bbox[2] - bbox[0]), max(1, bbox[3] - bbox[1])
    w, h = tw + pad_px * 2, th + pad_px * 2
    use_alpha = bg[3] < 255
    canvas = Image.new("RGBA" if use_alpha else "RGB", (w, h), bg if use_alpha else bg[:3])
    draw = ImageDraw.Draw(canvas)
    draw.multiline_text((pad_px - bbox[0], pad_px - bbox[1]), text, font=font,
                        fill=fg if use_alpha else fg[:3], align=align)
    return _save(canvas, output_dir, fmt="png", name="text")


# ---------------------------------------------------------------- analysis

def analyze_histogram(image, output_dir):
    rgb = image.convert("RGB")
    stat = _visible_stat(image, rgb)  # colours hidden behind transparent pixels are not part of the picture
    if stat is None:
        raise ValueError("the image is fully transparent, so it has no colours to measure")
    raw = stat.h
    channels = {}
    for idx, name in enumerate(("red", "green", "blue")):
        channels[name] = {
            "histogram": raw[idx * 256:(idx + 1) * 256],
            "mean": round(stat.mean[idx], 3),
            "median": stat.median[idx],
            "stddev": round(stat.stddev[idx], 3),
            "min": stat.extrema[idx][0],
            "max": stat.extrema[idx][1],
        }
    data = {"width": image.width, "height": image.height, "mode": image.mode, "channels": channels}
    path = os.path.join(output_dir, "histogram.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    return {"path": path, "format": "json", "props": {"channels": ["red", "green", "blue"],
                                                      "mean_rgb": [channels[c]["mean"] for c in ("red", "green", "blue")]}}


def analyze_palette(image, s, output_dir):
    n_colors = int(s.get("colors", 6))
    rgb = image.convert("RGBA" if _has_alpha(image) else "RGB")
    # Downscale very large images for fast median-cut quantisation.
    if max(rgb.size) > 512:
        rgb.thumbnail((512, 512), Image.Resampling.BILINEAR)
    if rgb.mode == "RGBA":
        # Fully transparent pixels are not part of the picture, whatever colour they store.
        data = rgb.tobytes()
        visible = b"".join(data[i:i + 3] for i in range(0, len(data), 4) if data[i + 3])
        if not visible:
            raise ValueError("the image is fully transparent, so it has no colours to extract")
        rgb = Image.frombytes("RGB", (len(visible) // 3, 1), visible)
    quant = rgb.quantize(colors=n_colors, method=Image.Quantize.MEDIANCUT)
    pal = quant.getpalette() or []
    counts = sorted(quant.getcolors(maxcolors=256) or [], reverse=True)
    total = max(1, sum(c for c, _ in counts))
    swatches = []
    for count, idx in counts[:n_colors]:
        r, g, b = pal[idx * 3:idx * 3 + 3]
        swatches.append({
            "hex": f"#{r:02x}{g:02x}{b:02x}",
            "rgb": [r, g, b],
            "share": round(count / total, 4),
        })
    payload = {"colors": swatches, "count": len(swatches)}
    path = os.path.join(output_dir, "palette.palette")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return {"path": path, "format": "palette", "props": {"count": len(swatches),
                                                         "colors": [c["hex"] for c in swatches]}}


def _split_paths(value):
    """Prefer the shortest existing name that leaves a valid list, including empty slots."""
    pieces = value.split(",")
    count = len(pieces)

    def name(start, end):
        return ",".join(pieces[start:end]).strip()

    def file_end(start, ends):
        for end in ends:
            path = name(start, end)
            if not path or os.path.isfile(path):
                return end

    # Build valid suffixes backwards. Try the nearest boundary first, as in the original list.
    whole = {count: count}
    for start in reversed(range(count)):
        end = file_end(start, reversed(whole))
        if end:
            whole[start] = end

    paths, start = [], 0
    while start < count:
        end = whole.get(start) or file_end(start, range(start + 1, count + 1))
        if not end:
            # Report the first missing name, without splitting an existing folder at a dot.
            limit = next(e for e in reversed(whole) if e > start)
            folder = os.path.dirname(name(start, limit))
            first = start + (folder.count(",") if folder and os.path.isdir(folder) else 0)
            end = next((e for e in range(first + 1, limit)
                        if os.path.splitext(pieces[e - 1].strip())[1][1:].isalnum()), limit)
            paths.append(name(start, end))
            break
        if path := name(start, end):
            paths.append(path)
        start = end
    return paths


def composite_grid(image, s):
    cols = max(1, int(s.get("columns", 2)))
    rows = max(1, int(s.get("rows", 2)))
    gap = max(0, int(s.get("gap", 8)))
    tile_w = max(32, int(s.get("tile_width", 240)))
    bg = _parse_color(s.get("background", "#ffffff"))
    extras = _split_paths(str(s.get("extra_images") or ""))
    if len(extras) + 1 > cols * rows:
        needed = -(-(len(extras) + 1) // cols)
        room = f"rows {needed}" if needed <= 12 else "more columns, or make several grids"
        raise ValueError(f"{len(extras) + 1} images do not fit a grid of {cols} columns and {rows} rows. Use {room}")
    sources = [image] + [_to_8bit(ImageOps.exif_transpose(_open({"path": p}))) for p in extras]
    ratio = image.height / max(1, image.width)
    tile_h = max(16, round(tile_w * ratio))
    canvas_w = cols * tile_w + max(0, cols - 1) * gap
    canvas_h = rows * tile_h + max(0, rows - 1) * gap
    use_alpha = bg[3] < 255 or any(_has_alpha(im) for im in sources)
    canvas = Image.new("RGBA" if use_alpha else "RGB", (canvas_w, canvas_h), bg if use_alpha else bg[:3])
    profiles = {_rgb_profile(im) for im in sources}
    if len(profiles) == 1 and None not in profiles:
        canvas.info["icc_profile"] = profiles.pop()
    total = cols * rows
    for idx in range(total):
        src = sources[idx % len(sources)]
        fitted = ImageOps.fit(src.convert("RGBA" if use_alpha else "RGB"), (tile_w, tile_h),
                              method=Image.Resampling.LANCZOS)
        r_i, c_i = divmod(idx, cols)
        x = c_i * (tile_w + gap)
        y = r_i * (tile_h + gap)
        if use_alpha:
            canvas.alpha_composite(fitted, (x, y))
        else:
            canvas.paste(fitted, (x, y))
    return canvas


def _write_tile(archive, name, tile, fmt, resolution=None):
    buf = io.BytesIO()
    options = _profile_options(tile, fmt)
    if resolution and fmt != "webp":
        options["dpi"] = resolution
    _for_export(tile, fmt).save(buf, fmt.upper(), **options)
    info = zipfile.ZipInfo(name, date_time=(2020, 1, 1, 0, 0, 0))
    archive.writestr(info, buf.getvalue())


def geometry_slice(image, s, output_dir, resolution=None):
    cols = max(1, int(s.get("columns", 2)))
    rows = max(1, int(s.get("rows", 2)))
    fmt = str(s.get("format", "png")).lower()
    ext = "jpg" if fmt == "jpeg" else fmt
    out = os.path.join(output_dir, "tiles.zip")
    w, h = image.size
    if cols > w or rows > h:
        raise ValueError(f"A {cols}x{rows} grid exceeds the {w}x{h} image. Each tile needs at least one pixel.")
    tiles = []
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for r_i in range(rows):
            y0 = round(r_i * h / rows)
            y1 = round((r_i + 1) * h / rows)
            for c_i in range(cols):
                x0 = round(c_i * w / cols)
                x1 = round((c_i + 1) * w / cols)
                tile = image.crop((x0, y0, x1, y1))
                name = f"tile_r{r_i + 1}_c{c_i + 1}.{ext}"
                _write_tile(zf, name, tile, fmt, resolution)
                tiles.append({"file": name, "row": r_i + 1, "col": c_i + 1, "width": tile.width, "height": tile.height})
        info = zipfile.ZipInfo("manifest.json", date_time=(2020, 1, 1, 0, 0, 0))
        zf.writestr(info, json.dumps({"columns": cols, "rows": rows, "tiles": tiles}, indent=2).encode("utf-8"))
    return {"path": out, "format": "zip",
            "props": {"format": "zip", "count": len(tiles), "columns": cols, "rows": rows,
                      "bytes": os.path.getsize(out)}}


def web_icon_set(image, s, output_dir):
    image = _to_8bit(image)
    if _has_alpha(image) and image.mode not in ("LA", "RGBA"):
        image = image.convert("LA" if image.mode in ("1", "L") else "RGBA")
    logo = _optimize_color_mode_losslessly(image).convert("RGBA")
    background = _parse_color(s.get("background", "transparent"))
    padding = s.get("padding", 0)
    pngs = {16: "favicon-16x16.png", 32: "favicon-32x32.png", 180: "apple-touch-icon.png",
            192: "android-chrome-192x192.png", 512: "android-chrome-512x512.png"}
    icons = {}
    for size in (*pngs, 48):
        side = size - 2 * round(size * padding / 100)
        dimensions = tuple(max(1, round(d * side / max(logo.size))) for d in logo.size)
        fitted = logo.resize(dimensions, Image.Resampling.LANCZOS)
        canvas = Image.new("RGBA", (size, size), background)
        canvas.alpha_composite(fitted, ((size - fitted.width) // 2, (size - fitted.height) // 2))
        icons[size] = canvas

    out = os.path.join(output_dir, "icons.zip")
    with zipfile.ZipFile(out, "w") as archive:
        def write(name, icon, fmt, **options):
            buf = io.BytesIO()
            icon.save(buf, fmt, **options)
            archive.writestr(zipfile.ZipInfo(name, date_time=(2020, 1, 1, 0, 0, 0)), buf.getvalue())

        for size, name in pngs.items():
            write(name, icons[size], "PNG")
        write("favicon.ico", icons[48], "ICO", sizes=[(16, 16), (32, 32), (48, 48)],
              append_images=[icons[16], icons[32]])
    return {"path": out, "format": "zip",
            "props": {"format": "zip", "count": len(pngs) + 1, "bytes": os.path.getsize(out)}}


def _playback_frames(im, max_frames):
    """Keep a separate APNG poster out of both playback timing and pixel compositing."""
    from PIL.PngImagePlugin import Blend, Disposal

    first = 1 if getattr(im, "default_image", False) else 0
    total = getattr(im, "n_frames", 1)
    stop = min(total, first + max_frames) if max_frames > 0 else total
    if not first:
        for index in range(stop):
            im.seek(index)
            yield im
        return

    # Pillow would blend the first frame over the poster. Decode each patch as
    # source pixels and apply it to a transparent canvas in playback order.
    canvas = Image.new("RGBA", im.size)
    for index in range(first, stop):
        im.seek(index)
        box, blend = im.dispose_extent, im.blend_op
        im.blend_op = Blend.OP_SOURCE
        patch = _to_8bit(im.crop(box)).convert("RGBA")
        previous = canvas.crop(box) if im.dispose_op == Disposal.OP_PREVIOUS else None
        if blend == Blend.OP_OVER:
            canvas.alpha_composite(patch, dest=box[:2])
        else:
            canvas.paste(patch, box)
        if "exif" in im.info:
            canvas.info["exif"] = im.info["exif"]
        yield canvas
        if previous is not None:
            canvas.paste(previous, box)
        elif im.dispose_op == Disposal.OP_BACKGROUND:
            canvas.paste((0, 0, 0, 0), box)


def animated_extract_frames(inp_path, s, output_dir):
    fmt = str(s.get("format", "png")).lower()
    max_frames = int(s.get("max_frames", 0))
    out = os.path.join(output_dir, "frames.zip")
    frames = []
    with Image.open(inp_path) as im, zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for idx, source in enumerate(_playback_frames(im, max_frames)):
            frame = _to_8bit(ImageOps.exif_transpose(source)).convert("RGBA")
            duration = int(im.info.get("duration", 100))
            buf = io.BytesIO()
            frame.save(buf, fmt.upper())
            name = f"frame_{idx + 1:04d}.{fmt}"
            info = zipfile.ZipInfo(name, date_time=(2020, 1, 1, 0, 0, 0))
            zf.writestr(info, buf.getvalue())
            frames.append({"file": name, "index": idx, "duration_ms": duration,
                           "width": frame.width, "height": frame.height})
        info = zipfile.ZipInfo("manifest.json", date_time=(2020, 1, 1, 0, 0, 0))
        zf.writestr(info, json.dumps({"frame_count": len(frames), "frames": frames}, indent=2).encode("utf-8"))
    return {"path": out, "format": "zip",
            "props": {"format": "zip", "frame_count": len(frames), "bytes": os.path.getsize(out)}}


def _in_colors_of(layer, base):
    """The layer in the colour space of the picture it is put on, whose profile the result keeps."""
    srgb = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    own, wanted = _rgb_profile(layer) or srgb, _rgb_profile(base) or srgb
    rgba = _to_rgb(layer).convert("RGBA")
    if own == wanted:
        return rgba
    try:
        own, wanted = (ImageCms.ImageCmsProfile(io.BytesIO(profile)) for profile in (own, wanted))
        colors = ImageCms.profileToProfile(rgba.convert("RGB"), own, wanted)
    except (ImageCms.PyCMSError, OSError):
        return rgba         # a damaged profile says nothing about the colours
    colors.putalpha(rgba.getchannel("A"))
    return colors


def composite_overlay(image, s):
    ov_path = str(s.get("overlay_path") or "").strip()
    pos = str(s.get("position", "bottom-right"))
    scale_frac = float(s.get("scale", 0.25))
    opacity = max(0.0, min(1.0, float(s.get("opacity", 0.85))))
    margin = int(s.get("margin", 16))

    base = image.convert("RGBA")
    if ov_path:
        with Image.open(ov_path) as ov_im:
            ov = _in_colors_of(_to_8bit(ImageOps.exif_transpose(ov_im)), image)
    else:
        ov = base.copy()
    target_w = max(1, int(round(base.width * scale_frac)))
    target_h = max(1, int(round(ov.height * (target_w / max(1, ov.width)))))
    if scale_frac <= 1 and target_h > base.height:      # as wide as asked, a tall logo would be cut off
        target_w, target_h = max(1, round(target_w * base.height / target_h)), base.height
    ov = ov.resize((target_w, target_h), Image.Resampling.LANCZOS)
    if opacity < 1.0:
        alpha = ov.getchannel("A").point(lambda a: int(round(a * opacity)))
        ov.putalpha(alpha)
    if pos == "center":
        x = round((base.width - ov.width) / 2)
        y = round((base.height - ov.height) / 2)
    else:
        gx, gy = GRAVITY.get(pos, (1.0, 1.0))
        x, y = _place(base.width, ov.width, margin, gx), _place(base.height, ov.height, margin, gy)
    base.alpha_composite(ov, (x, y))
    return base if _has_alpha(image) else base.convert("RGB")


def composite_blend(image, s):
    top_path = str(s.get("top_path") or "").strip()
    mode = str(s.get("mode", "multiply")).lower()
    opacity = max(0.0, min(1.0, float(s.get("opacity", 0.5))))

    base = image.convert("RGB")
    if top_path:
        with Image.open(top_path) as top_im:
            layer = _in_colors_of(_to_8bit(ImageOps.exif_transpose(top_im)), image).resize(base.size, Image.Resampling.LANCZOS)
            top = layer.convert("RGB")
    else:
        top = base.copy()

    if mode == "multiply":
        blended = ImageChops.multiply(base, top)
    elif mode == "screen":
        blended = ImageChops.screen(base, top)
    elif mode == "overlay":
        blended = ImageChops.overlay(base, top)
    elif mode == "difference":
        blended = ImageChops.difference(base, top)
    elif mode == "darken":
        blended = ImageChops.darker(base, top)
    elif mode == "lighten":
        blended = ImageChops.lighter(base, top)
    elif mode == "add":
        blended = ImageChops.add(base, top)
    else:
        raise ValueError(f"unsupported blend mode: {mode}")

    out = Image.blend(base, blended, opacity)
    if top_path:
        out = Image.composite(out, base, layer.getchannel("A"))
    if _has_alpha(image):
        rgba = out.convert("RGBA")
        rgba.putalpha(image.convert("RGBA").getchannel("A"))
        return rgba
    return out


def composite_mask(image, s):
    mask_path = str(s.get("mask_path") or "").strip()
    invert_mask = bool(s.get("invert", False))
    rgba = image.convert("RGBA")
    if mask_path:
        with Image.open(mask_path) as m_im:
            mask = _to_8bit(ImageOps.exif_transpose(m_im)).convert("L").resize(rgba.size, Image.Resampling.LANCZOS)
    else:
        mask = Image.new("L", rgba.size, 0)
        pad_x = max(1, rgba.width // 10)
        pad_y = max(1, rgba.height // 10)
        ImageDraw.Draw(mask).ellipse([pad_x, pad_y, rgba.width - pad_x, rgba.height - pad_y], fill=255)
    if invert_mask:
        mask = ImageOps.invert(mask)
    rgba.putalpha(ImageChops.multiply(rgba.getchannel("A"), mask))  # what was transparent stays transparent
    return rgba


def _natural_name_key(name):
    parts = re.split(r"([0-9]+)", name)  # every second part is a number
    return ([int(part) if i % 2 else part for i, part in enumerate(parts)], name)


def _load_frames_from_zip(zip_path):
    frames = []
    img_exts = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".tif", ".tiff")
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = sorted((n for n in zf.namelist() if not n.endswith("/") and n.lower().endswith(img_exts)),
                       key=_natural_name_key)
        for name in names:
            data = zf.read(name)
            if data.startswith(b"\0\5\x16\7"):  # Finder data that macOS zips beside each picture, as "._1.png"
                continue
            with Image.open(io.BytesIO(data)) as im:
                im.load()
                frames.append((name, _to_8bit(ImageOps.exif_transpose(im)).convert("RGBA")))
    if not frames:
        raise ValueError("ZIP archive contains no image frames")
    if len({os.path.basename(name) for name, _ in frames}) == len(frames):
        return [(os.path.basename(name), im) for name, im in frames]
    return frames  # walk/1.png and run/1.png: only the full path tells them apart


def _gif_frame(frame):
    # Reserve index zero even on opaque frames so disposal clears to transparency.
    colors = frame.convert("RGB").quantize(colors=255)
    indexed = colors.point(lambda i: i + 1)
    indexed.putpalette([0, 0, 0] + colors.getpalette())
    indexed.paste(0, mask=frame.getchannel("A").point(lambda a: 255 if a < 128 else 0))
    indexed.info["transparency"] = 0
    return indexed


def _apply_color_adjustments(rgb, temperature, tint_val, brightness, contrast, saturation):
    if temperature != 0.0 or tint_val != 0.0:
        t = max(-100.0, min(100.0, temperature)) / 100.0
        m = max(-100.0, min(100.0, tint_val)) / 100.0
        gains = (
            1.0 + 0.14 * t + 0.05 * m,
            1.0 + 0.04 * t - 0.12 * m,
            1.0 - 0.14 * t + 0.05 * m,
        )
        bands = []
        for band, gain in zip(rgb.split(), gains):
            lut = [max(0, min(255, round(i * gain))) for i in range(256)]
            bands.append(band.point(lut))
        rgb = Image.merge("RGB", bands)
    if brightness != 0.0:
        rgb = ImageEnhance.Brightness(rgb).enhance(max(0.0, 1.0 + brightness / 100.0))
    if contrast != 0.0:
        rgb = ImageEnhance.Contrast(rgb).enhance(max(0.0, 1.0 + contrast / 100.0))
    if saturation != 0.0:
        rgb = ImageEnhance.Color(rgb).enhance(max(0.0, 1.0 + saturation / 100.0))
    return rgb


def animated_color_adjust(inp_path, s, output_dir):
    temperature = float(s.get("temperature", 0.0))
    tint_val = float(s.get("tint", 0.0))
    brightness = float(s.get("brightness", 0.0))
    contrast = float(s.get("contrast", 0.0))
    saturation = float(s.get("saturation", 0.0))
    frames, durations = [], []
    with Image.open(inp_path) as im:
        src_fmt = (im.format or "").lower()
        fmt = "webp" if src_fmt == "webp" else "gif"
        loop = im.info.get("loop")  # a GIF without a loop count plays once, and 0 would repeat it forever
        for source in _playback_frames(im, 0):
            rgba = _to_8bit(ImageOps.exif_transpose(source)).convert("RGBA")
            # Read the time after the pixels: WebP only knows it once the frame is loaded.
            durations.append(max(10 if fmt == "gif" else 1, int(im.info.get("duration", 100))))
            rgb = _apply_color_adjustments(rgba.convert("RGB"), temperature, tint_val, brightness, contrast, saturation)
            out_frame = rgb.convert("RGBA")
            out_frame.putalpha(rgba.getchannel("A"))
            frames.append(out_frame)
    w, h = frames[0].size
    out = os.path.join(output_dir, f"animation.{fmt}")
    transparent = any(f.getchannel("A").getextrema()[0] < 255 for f in frames)
    if fmt == "webp":
        webp_opts = {"save_all": True, "append_images": frames[1:], "duration": durations, "loop": loop or 0}
        if transparent:
            webp_opts["background"] = (0, 0, 0, 0)
            webp_opts["kmax"] = 1
        frames[0].save(out, format="WEBP", **webp_opts)
    else:
        options = {"optimize": True}
        if transparent:
            norm = [_gif_frame(f) for f in frames]
            options = {"disposal": 2, "optimize": False}
        else:
            norm = [f.convert("RGB").quantize(colors=256, method=Image.Quantize.MEDIANCUT,
                                              dither=Image.Dither.FLOYDSTEINBERG) for f in frames]
        norm[0].save(out, format="GIF", save_all=True, append_images=norm[1:],
                     duration=durations, loop=loop, **options)
    return {"path": out, "format": fmt,
            "props": {"width": w, "height": h, "frames": len(frames), "loop": loop, "format": fmt}}


def animated_assemble(zip_path, s, output_dir):
    fps = max(0.5, float(s.get("fps", 10.0)))
    loop = max(0, int(s.get("loop", 0)))
    fmt = str(s.get("format", "gif")).lower()
    frames = [im for _, im in _load_frames_from_zip(zip_path)]
    w, h = frames[0].size
    # Fit frames of another shape inside the first one's size, never stretch them.
    norm = [f if f.size == (w, h) else ImageOps.pad(f, (w, h), Image.Resampling.LANCZOS, color=(0, 0, 0, 0)) for f in frames]
    # GIF counts time in 10 ms steps, and players slow a 10 ms frame down to 100 ms.
    unit = 10 if fmt == "gif" else 1
    requested = fps
    fps = min(fps, 50.0) if fmt == "gif" else fps
    # Round when each frame ends, not how long it lasts, so rounding never adds up.
    ends = [round(i * 1000.0 / fps / unit) * unit for i in range(len(norm) + 1)]
    durations = [end - start for start, end in zip(ends, ends[1:])]
    out = os.path.join(output_dir, f"animation.{fmt}")
    transparent = any(f.getchannel("A").getextrema()[0] < 255 for f in norm)
    if fmt == "webp":
        # Cropping frames to opaque rectangles can make WebP lose the canvas alpha flag.
        norm[0].save(out, format="WEBP", save_all=True, append_images=norm[1:],
                     duration=durations, loop=loop, kmax=1 if transparent else None)
    else:
        options = {"optimize": True}
        if transparent:
            norm = [_gif_frame(f) for f in norm]
            options = {"disposal": 2, "optimize": False}  # keep the reserved palette entry
        else:
            norm = [f.convert("P", palette=Image.Palette.ADAPTIVE) for f in norm]
        norm[0].save(out, format="GIF", save_all=True, append_images=norm[1:],
                     duration=durations, loop=loop, **options)
    props = {"width": w, "height": h, "frames": len(norm), "fps": fps, "format": fmt}
    if fps != requested:
        props["requested_fps"] = requested
        props["warnings"] = [f"GIF kept all frames at 50 fps. Use WebP for {requested:g} fps at the original duration."]
    return {"path": out, "format": fmt, "props": props}


def sprite_pack(zip_path, s, output_dir):
    cols = int(s.get("columns", 0))
    padding = max(0, int(s.get("padding", 2)))
    trim_frames = bool(s.get("trim", False))
    loaded = _load_frames_from_zip(zip_path)
    sprites = []
    for name, im in loaded:
        if trim_frames:
            bbox = im.getbbox()
            if bbox:
                im = im.crop(bbox)
        sprites.append((name, im))
    count = len(sprites)
    cols = cols if cols > 0 else max(1, math.ceil(math.sqrt(count)))
    rows = math.ceil(count / cols)
    cell_w = max(im.width for _, im in sprites)
    cell_h = max(im.height for _, im in sprites)
    sheet_w = cols * cell_w + max(0, cols - 1) * padding
    sheet_h = rows * cell_h + max(0, rows - 1) * padding
    sheet = Image.new("RGBA", (sheet_w, sheet_h), (0, 0, 0, 0))
    atlas = []
    for idx, (name, im) in enumerate(sprites):
        r, c = divmod(idx, cols)
        x = c * (cell_w + padding)
        y = r * (cell_h + padding)
        sheet.paste(im, (x, y))
        atlas.append({"name": name, "x": x, "y": y, "w": im.width, "h": im.height})
    saved = _save(sheet, output_dir, fmt="png", name="spritesheet")
    saved["props"]["frames"] = count
    saved["props"]["columns"] = cols
    saved["props"]["rows"] = rows
    saved["props"]["atlas"] = atlas
    return saved


def _sprite_filename(name):
    if not isinstance(name, str) or not name.strip():
        raise ValueError("expected a non-empty frame name")
    # Keep folders such as walk/1.png and run/1.png distinct on every platform.
    parts = name.split("/")
    if any(part in ("", ".", "..") or part.endswith((" ", ".")) or PureWindowsPath(part).is_reserved()
           or re.search(r'[<>:"\\|?*\x00-\x1f\ud800-\udfff]', part) for part in parts):
        raise ValueError("use a safe relative frame name with forward slashes")
    return name if name.lower().endswith(".png") else name + ".png"


def _sprite_frames(atlas_path, size):
    with open(atlas_path, encoding="utf-8-sig") as source:
        atlas = json.load(source)
    if isinstance(atlas, dict):
        atlas = atlas.get("atlas")
    if not isinstance(atlas, list) or not atlas:
        raise ValueError("expected a non-empty JSON atlas list")
    width, height = size
    frames = []
    files, folders = {"manifest.json"}, set()
    pixels = 0
    for index, entry in enumerate(atlas, 1):
        if not isinstance(entry, dict):
            raise ValueError(f"Atlas entry {index}: expected a frame object")
        name = entry.get("name")
        try:
            filename = _sprite_filename(name)
        except ValueError as exc:
            raise ValueError(f"Atlas entry {index}: {exc}") from exc
        label = f"Atlas entry {index} ({name})"
        if any(type(entry.get(key)) is not int for key in ("x", "y", "w", "h")):
            raise ValueError(f"{label}: x, y, w and h must be integers")
        x, y, w, h = (entry[key] for key in ("x", "y", "w", "h"))
        if x < 0 or y < 0 or w < 1 or h < 1 or x + w > width or y + h > height:
            raise ValueError(f"{label}: rectangle ({x}, {y}, {w}, {h}) does not fit the {width}x{height} sheet")
        key = unicodedata.normalize("NFC", filename).casefold()
        parents = {str(parent) for parent in PurePosixPath(key).parents}
        if key in files or key in folders or parents & files:
            raise ValueError(f"{label}: conflicting output name {filename}")
        files.add(key)
        folders.update(parents)
        pixels += w * h
        if pixels > Image.MAX_IMAGE_PIXELS:
            raise ValueError(f"{label}: too many pixels across all frames")
        frames.append({"name": name, "file": filename, "x": x, "y": y, "w": w, "h": h})
    return frames


def sprite_unpack(image, atlas_path, output_dir):
    frames = _sprite_frames(atlas_path, image.size)
    out = os.path.join(output_dir, "sprites.zip")
    # Publish only a complete archive, even if a frame cannot be encoded.
    with tempfile.TemporaryDirectory(dir=output_dir) as work:
        staged = os.path.join(work, "sprites.zip")
        with zipfile.ZipFile(staged, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for frame in frames:
                x, y = frame["x"], frame["y"]
                tile = image.crop((x, y, x + frame["w"], y + frame["h"]))
                _write_tile(archive, frame["file"], tile, "png")
            manifest = {"frame_count": len(frames), "frames": frames}
            info = zipfile.ZipInfo("manifest.json", date_time=(2020, 1, 1, 0, 0, 0))
            archive.writestr(info, json.dumps(manifest, indent=2).encode("utf-8"))
        os.replace(staged, out)
    return {"path": out, "format": "zip",
            "props": {"format": "zip", "frame_count": len(frames), "bytes": os.path.getsize(out)}}


def inspect_color_profile(icc_path, output_dir):
    prof = ImageCms.getOpenProfile(icc_path)
    data = {
        "description": (ImageCms.getProfileDescription(prof) or "").strip(),
        "name": (ImageCms.getProfileName(prof) or "").strip(),
        "copyright": (ImageCms.getProfileCopyright(prof) or "").strip(),
        "manufacturer": (ImageCms.getProfileManufacturer(prof) or "").strip(),
        "model": (ImageCms.getProfileModel(prof) or "").strip(),
        "color_space": str(prof.profile.xcolor_space).strip(),
        "connection_space": str(prof.profile.connection_space).strip(),
        "device_class": str(prof.profile.device_class).strip(),
        "version": str(prof.profile.version),
        "rendering_intent": int(prof.profile.rendering_intent),
        "size_bytes": os.path.getsize(icc_path),
    }
    out = os.path.join(output_dir, "icc-profile.json")
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    return {"path": out, "format": "json",
            "props": {"color_space": data["color_space"], "description": data["description"]}}


def _convert_to_srgb_losslessly(img):
    """Convert embedded CMYK or wide-gamut ICC profiles to sRGB so colors stay true after stripping ICC."""
    icc_bytes = img.info.get("icc_profile")
    if icc_bytes:
        try:
            src_profile = ImageCms.ImageCmsProfile(io.BytesIO(icc_bytes))
            srgb_profile = ImageCms.createProfile("sRGB")
            return ImageCms.profileToProfile(img, src_profile, srgb_profile, outputMode="RGB")
        except Exception:
            pass
    return img


def _optimize_color_mode_losslessly(img):
    """Normalize color mode to sRGB RGB/RGBA and drop fully opaque redundant alpha channels."""
    alpha = None
    if img.mode == "I;16" and "transparency" in img.info:
        opacity = [255] * 65536
        opacity[img.info["transparency"]] = 0
        alpha = img.convert("I").point(opacity, mode="L")
        img = img.convert("L")
        img.info.pop("transparency", None)
    elif _has_alpha(img):
        if img.mode not in ("LA", "RGBA"):
            img = img.convert("LA" if img.mode in ("1", "L") else "RGBA")
        alpha = img.getchannel("A")
        img = img.getchannel("L") if img.mode == "LA" else img.convert("RGB")
    img = _convert_to_srgb_losslessly(img)
    if img.mode != "RGB":
        img = img.convert("RGB")
    if alpha is not None and alpha.getextrema()[0] < 255:
        img.putalpha(alpha)
    return img


def _encode_webp_bytes(img, **webp_kwargs):
    buf = io.BytesIO()
    img.save(buf, format="WEBP", **webp_kwargs)
    return buf.getvalue()


class WebPBudgetError(ValueError):
    pass


def compress_web_budget(image_ref, s, output_dir):
    """3-stage hybrid WebP optimizer: exact lossless -> alpha-cleaned lossless -> binary-search KB cap."""
    file_path = image_ref["path"]
    max_size_kb = max(1, int(s.get("max_size_kb", 150)))
    max_size_bytes = max_size_kb * 1024
    strict_lossless = bool(s.get("strict_lossless", False))

    with Image.open(file_path) as source:
        if getattr(source, "n_frames", 1) > 1:
            raise ValueError("WebP budget compression requires a single-frame image to avoid losing frames")
        img = ImageOps.exif_transpose(source)
    original_dimensions = img.size
    img = _optimize_color_mode_losslessly(_to_8bit(img))

    # Stage 1: Strict mathematical lossless WebP (exact RGB)
    webp_bytes = _encode_webp_bytes(img, lossless=True, quality=100, method=6, exact=True)
    mode_used = "Stage 1: Lossless (Exact)"
    stage_num = 1
    best_q = 100

    # Stage 2: Mathematical lossless WebP with invisible alpha RGB cleaned
    if len(webp_bytes) > max_size_bytes and img.mode == "RGBA":
        candidate = _encode_webp_bytes(img, lossless=True, quality=100, method=6, exact=False)
        if len(candidate) < len(webp_bytes):
            webp_bytes = candidate
            mode_used = "Stage 2: Lossless (Alpha-Cleaned)"
            stage_num = 2

    # Stage 3: Binary search highest visually-lossless WebP quality <= target cap
    if len(webp_bytes) > max_size_bytes and not strict_lossless:
        low, high = 1, 100
        best_bytes = None
        while low <= high:
            mid_q = (low + high) // 2
            candidate = _encode_webp_bytes(
                img, lossless=False, quality=mid_q, method=6, alpha_quality=100
            )
            if len(candidate) <= max_size_bytes:
                best_bytes = candidate
                best_q = mid_q
                low = mid_q + 1
            else:
                high = mid_q - 1
        if best_bytes is None:
            raise WebPBudgetError(f"Could not fit the WebP within {max_size_kb} KB at {img.width}x{img.height}.")
        webp_bytes = best_bytes
        mode_used = f"Stage 3: BinarySearch (Q={best_q})"
        stage_num = 3

    out_path = os.path.join(output_dir, "compressed.webp")
    with open(out_path, "wb") as f:
        f.write(webp_bytes)

    with Image.open(out_path) as verify_img:
        if verify_img.size != original_dimensions:
            raise RuntimeError(f"Dimension mismatch! {original_dimensions} -> {verify_img.size}")

    bytes_before = os.path.getsize(file_path)
    bytes_after = len(webp_bytes)
    props = _props(img, "webp")
    props.update({
        "bytes_before": bytes_before,
        "bytes_after": bytes_after,
        "saved_percent": round((1.0 - bytes_after / max(1, bytes_before)) * 100.0, 2),
        "stage": stage_num,
        "quality": best_q,
        "mode_used": mode_used,
        "under_budget": bytes_after <= max_size_bytes,
    })
    return {"path": out_path, "format": "webp", "props": props}


IMAGE_TO_IMAGE = {
    "image.geometry.scale": scale,
    "image.geometry.resize": resize,
    "image.geometry.rotate": rotate,
    "image.geometry.crop": crop,
    "image.geometry.flip": flip,
    "image.geometry.trim": trim,
    "image.geometry.auto-orient": auto_orient,
    "image.geometry.pad": pad,
    "image.adjust.invert": invert,
    "image.adjust.grayscale": grayscale,
    "image.adjust.posterize": posterize,
    "image.adjust.auto-enhance": auto_enhance,
    "image.adjust.brightness-contrast": brightness_contrast,
    "image.adjust.curves": curves,
    "image.adjust.hue-saturation": hue_saturation,
    "image.adjust.levels": levels,
    "image.adjust.threshold": threshold,
    "image.adjust.tint": tint,
    "image.adjust.white-balance": white_balance,
    "image.filter.blur": blur,
    "image.filter.sharpen": sharpen,
    "image.filter.pixelate": pixelate,
    "image.filter.vignette": vignette,
    "image.color.convert-profile": convert_profile,
    "image.composite.border": border,
    "image.composite.blend": composite_blend,
    "image.composite.grid": composite_grid,
    "image.composite.mask": composite_mask,
    "image.composite.overlay": composite_overlay,
    "image.composite.text": composite_text,
    "image.composite.watermark": watermark,
}

# These only move or resample pixels, or report on the file, so 16-bit input stays 16-bit.
KEEPS_16_BIT = (
    "image.geometry.scale",
    "image.geometry.resize",
    "image.geometry.rotate",
    "image.geometry.crop",
    "image.geometry.flip",
    "image.geometry.trim",
    "image.geometry.auto-orient",
    "image.analyze.properties",
)

# Resampling and filtering need real pixel values, not palette indexes or single bits.

# ---------------------------------------------------------------- design.brand.*

_BRAND_ZIP_DATE = (1980, 1, 1, 0, 0, 0)
_BRAND_LAYOUTS = {
    "social-card": (1200, 1200),
    "og-banner": (1200, 630),
    "poster": (1080, 1350),
    "slide": (1600, 900),
}


def _rgb_to_hex(rgb):
    r, g, b = (max(0, min(255, int(round(c)))) for c in rgb)
    return f"#{r:02x}{g:02x}{b:02x}"


def _hex_to_rgb(value):
    s = value.strip().lstrip("#")
    if len(s) == 3:
        s = "".join(c * 2 for c in s)
    return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))


def _rgb_to_hsl(rgb):
    r, g, b = (c / 255.0 for c in rgb)
    mx, mn = max(r, g, b), min(r, g, b)
    l = (mx + mn) / 2.0
    if mx == mn:
        return (0.0, 0.0, l)
    d = mx - mn
    s = d / (2.0 - mx - mn) if l > 0.5 else d / (mx + mn)
    if mx == r:
        h = (g - b) / d + (6.0 if g < b else 0.0)
    elif mx == g:
        h = (b - r) / d + 2.0
    else:
        h = (r - g) / d + 4.0
    return ((h * 60.0) % 360.0, s, l)


def _hsl_to_rgb(h, s, l):
    h = (h % 360.0) / 360.0
    s = max(0.0, min(1.0, s))
    l = max(0.0, min(1.0, l))
    if s == 0.0:
        v = int(round(l * 255))
        return (v, v, v)
    q = l * (1.0 + s) if l < 0.5 else l + s - l * s
    p = 2.0 * l - q
    def hue_to_rgb(t):
        t = t % 1.0
        if t < 1.0 / 6.0:
            return p + (q - p) * 6.0 * t
        if t < 0.5:
            return q
        if t < 2.0 / 3.0:
            return p + (q - p) * (2.0 / 3.0 - t) * 6.0
        return p
    return (
        int(round(hue_to_rgb(h + 1.0 / 3.0) * 255)),
        int(round(hue_to_rgb(h) * 255)),
        int(round(hue_to_rgb(h - 1.0 / 3.0) * 255)),
    )


def _rel_luminance(rgb):
    def chan(c):
        v = c / 255.0
        return v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4
    r, g, b = (chan(c) for c in rgb)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _contrast_ratio(rgb1, rgb2):
    l1, l2 = _rel_luminance(rgb1), _rel_luminance(rgb2)
    hi, lo = (l1, l2) if l1 >= l2 else (l2, l1)
    return round((hi + 0.05) / (lo + 0.05), 2)


def _mix_rgb(c1, c2, t):
    return tuple(int(round(c1[i] * (1.0 - t) + c2[i] * t)) for i in range(3))


def _rgb_dist(c1, c2):
    return math.sqrt(sum((c1[i] - c2[i]) ** 2 for i in range(3)))


def _hue_dist(h1, h2):
    d = abs(h1 - h2) % 360.0
    return min(d, 360.0 - d)


def _best_on_color(bg_rgb):
    white = (255, 255, 255)
    ink = (15, 23, 42)
    cw = _contrast_ratio(white, bg_rgb)
    ci = _contrast_ratio(ink, bg_rgb)
    return white if cw >= ci else ink


def _ensure_contrast(fg_rgb, bg_rgb, min_ratio=4.6):
    if _contrast_ratio(fg_rgb, bg_rgb) >= min_ratio:
        return fg_rgb
    bg_lum = _rel_luminance(bg_rgb)
    target = (255, 255, 255) if bg_lum < 0.35 else (11, 15, 25)
    h, s, l = _rgb_to_hsl(fg_rgb)
    for step in range(1, 25):
        t = step / 24.0
        cand = _mix_rgb(fg_rgb, target, t)
        if _contrast_ratio(cand, bg_rgb) >= min_ratio:
            return cand
    return target


def _color_entry(rgb):
    h, s, l = _rgb_to_hsl(rgb)
    return {
        "hex": _rgb_to_hex(rgb),
        "rgb": [rgb[0], rgb[1], rgb[2]],
        "hsl": [round(h, 1), round(s * 100.0, 1), round(l * 100.0, 1)],
    }


def _contrast_entry(fg_rgb, bg_rgb):
    ratio = _contrast_ratio(fg_rgb, bg_rgb)
    return {
        "foreground": _rgb_to_hex(fg_rgb),
        "background": _rgb_to_hex(bg_rgb),
        "ratio": ratio,
        "aa_normal": ratio >= 4.5,
        "aa_large": ratio >= 3.0,
        "aaa_normal": ratio >= 7.0,
    }


def _brand_clean_text(text):
    if not text:
        return ""
    cleaned = unicodedata.normalize("NFKC", str(text))
    cleaned = cleaned.replace("\u2014", "-").replace("\u2013", "-").replace("\u2018", "'").replace("\u2019", "'")
    cleaned = cleaned.replace("\u201c", '"').replace("\u201d", '"').replace("\u2026", "...")
    out = []
    for ch in cleaned:
        if ch in ("\n", "\t"):
            out.append(" ")
        elif 32 <= ord(ch) <= 126 or 160 <= ord(ch) <= 255:
            out.append(ch)
    return " ".join("".join(out).split())


def _brand_font(size):
    return ImageFont.load_default(size=max(8, int(round(size))))


def _brand_wrap(text, font, max_width):
    words = _brand_clean_text(text).split()
    if not words:
        return []
    lines = []
    current = words[0]
    for word in words[1:]:
        candidate = f"{current} {word}"
        if font.getlength(candidate) <= max_width:
            current = candidate
        else:
            lines.append(current)
            current = word
    lines.append(current)
    return lines


def _brand_fit_text(text, max_width, max_lines, start_size, min_size=14):
    clean = _brand_clean_text(text)
    if not clean:
        return (_brand_font(start_size), [])
    for size in range(start_size, min_size - 1, -2):
        font = _brand_font(size)
        lines = _brand_wrap(clean, font, max_width)
        if len(lines) <= max_lines and all(font.getlength(ln) <= max_width + 2 for ln in lines):
            return (font, lines)
    font = _brand_font(min_size)
    lines = _brand_wrap(clean, font, max_width)[:max_lines]
    if len(lines) == max_lines and font.getlength(lines[-1]) > max_width:
        last = lines[-1]
        while len(last) > 4 and font.getlength(last + "...") > max_width:
            last = last[:-1]
        lines[-1] = last.rstrip() + "..."
    return (font, lines)


def _extract_brand_dna(image, brand_name="", mode="auto"):
    src_w, src_h = image.size
    rgba = image.convert("RGBA")
    scale = min(1.0, 180.0 / max(src_w, src_h, 1))
    sw, sh = max(1, int(round(src_w * scale))), max(1, int(round(src_h * scale)))
    small = rgba.resize((sw, sh), Image.Resampling.LANCZOS)
    pixels = list(small.getdata())

    # Bucket opaque pixels into 32x32x32 bins for 100% deterministic clustering
    bins = {}
    border_lums = []
    all_lums = []
    bw = max(1, int(round(sw * 0.08)))
    bh = max(1, int(round(sh * 0.08)))
    for idx, (r, g, b, a) in enumerate(pixels):
        if a < 128:
            continue
        x = idx % sw
        y = idx // sw
        lum = _rel_luminance((r, g, b))
        all_lums.append(lum)
        if x < bw or x >= sw - bw or y < bh or y >= sh - bh:
            border_lums.append(lum)
        key = (r >> 3, g >> 3, b >> 3)
        entry = bins.get(key)
        if entry is None:
            bins[key] = [1, r, g, b]
        else:
            entry[0] += 1
            entry[1] += r
            entry[2] += g
            entry[3] += b

    total_opaque = sum(v[0] for v in bins.values())
    if total_opaque == 0:
        clusters = [((37, 99, 235), 1.0)]
        mean_border_lum = 0.9
    else:
        raw = []
        for count, sr, sg, sb in bins.values():
            rgb = (int(round(sr / count)), int(round(sg / count)), int(round(sb / count)))
            raw.append((count, rgb))
        raw.sort(key=lambda item: (-item[0], item[1]))
        merged = []
        for count, rgb in raw[:96]:
            placed = False
            for m in merged:
                if _rgb_dist(rgb, m[1]) < 28.0:
                    tc = m[0] + count
                    m[1] = tuple(int(round((m[1][i] * m[0] + rgb[i] * count) / tc)) for i in range(3))
                    m[0] = tc
                    placed = True
                    break
            if not placed:
                merged.append([count, rgb])
        merged.sort(key=lambda item: (-item[0], item[1]))
        clusters = [(m[1], m[0] / total_opaque) for m in merged[:16]]
        mean_border_lum = (sum(border_lums) / len(border_lums)) if border_lums else (sum(all_lums) / len(all_lums))

    if mode in ("light", "dark"):
        default_theme = mode
    else:
        default_theme = "dark" if mean_border_lum < 0.34 else "light"

    # Score chromatic candidates for primary / secondary / accent
    scored = []
    for rgb, share in clusters:
        h, s, l = _rgb_to_hsl(rgb)
        if s >= 0.14 and 0.08 <= l <= 0.90:
            score = (share ** 0.55) * (0.35 + 1.85 * s) * (1.0 - 0.85 * abs(l - 0.48))
            scored.append((score, rgb, h, s, l, share))
    scored.sort(key=lambda item: (-item[0], item[1]))

    if scored:
        primary = scored[0][1]
    else:
        # Monochrome / neutral image: choose strongest non-white or non-black tone
        non_extreme = [rgb for rgb, _ in clusters if 0.06 <= _rgb_to_hsl(rgb)[2] <= 0.88]
        primary = non_extreme[0] if non_extreme else (37, 99, 235)

    ph, ps, pl = _rgb_to_hsl(primary)

    secondary = None
    for _, rgb, h, s, l, _ in scored[1:]:
        if _rgb_dist(rgb, primary) >= 48.0 and _hue_dist(h, ph) >= 22.0:
            secondary = rgb
            break
    if secondary is None:
        secondary = _hsl_to_rgb((ph + 34.0) % 360.0, max(0.32, min(0.85, ps * 0.88 + 0.08)), max(0.26, min(0.62, pl)))

    sh_hue, ss, sl = _rgb_to_hsl(secondary)

    accent = None
    for _, rgb, h, s, l, _ in scored[1:]:
        if _rgb_dist(rgb, primary) >= 52.0 and _rgb_dist(rgb, secondary) >= 48.0:
            accent = rgb
            break
    if accent is None:
        accent = _hsl_to_rgb((ph + 155.0) % 360.0, max(0.55, min(0.92, ps + 0.18)), 0.52)

    # Build light & dark surface systems with guaranteed WCAG AA/AAA contrast
    light_bg = _mix_rgb((250, 251, 252), primary, 0.04)
    light_surface = (255, 255, 255)
    light_surface_alt = _mix_rgb((244, 246, 249), primary, 0.07)
    light_border = _mix_rgb((226, 232, 240), primary, 0.14)
    light_ink = _ensure_contrast(_mix_rgb((15, 23, 42), primary, 0.12), light_bg, 11.0)
    light_muted = _ensure_contrast(_mix_rgb((71, 85, 105), primary, 0.10), light_bg, 4.8)

    dark_bg = _mix_rgb((10, 13, 20), primary, 0.09)
    dark_surface = _mix_rgb((19, 24, 35), primary, 0.12)
    dark_surface_alt = _mix_rgb((28, 35, 50), primary, 0.15)
    dark_border = _mix_rgb((46, 56, 76), primary, 0.18)
    dark_ink = _ensure_contrast((248, 250, 252), dark_bg, 12.0)
    dark_muted = _ensure_contrast(_mix_rgb((168, 179, 198), primary, 0.08), dark_bg, 5.0)

    on_primary = _best_on_color(primary)
    on_secondary = _best_on_color(secondary)
    on_accent = _best_on_color(accent)

    # Mood classification
    if ps < 0.14:
        mood = "dark-luxury" if default_theme == "dark" else "minimal-monochrome"
    elif default_theme == "dark" and pl < 0.55:
        mood = "dark-luxury"
    elif ps >= 0.62:
        mood = "bold-vibrant"
    elif 70.0 <= ph <= 165.0:
        mood = "fresh-organic"
    elif 170.0 <= ph <= 265.0:
        mood = "cool-technical"
    else:
        mood = "warm-editorial"

    clean_name = _brand_clean_text(brand_name) or "Brand System"

    extracted_swatches = [
        {**_color_entry(rgb), "share": round(share, 4)}
        for rgb, share in clusters[:6]
    ]

    contrast_checks = {
        "ink_on_light_bg": _contrast_entry(light_ink, light_bg),
        "muted_on_light_bg": _contrast_entry(light_muted, light_bg),
        "ink_on_dark_bg": _contrast_entry(dark_ink, dark_bg),
        "muted_on_dark_bg": _contrast_entry(dark_muted, dark_bg),
        "on_primary": _contrast_entry(on_primary, primary),
        "on_secondary": _contrast_entry(on_secondary, secondary),
        "on_accent": _contrast_entry(on_accent, accent),
        "primary_on_light_surface": _contrast_entry(primary, light_surface),
        "primary_on_dark_surface": _contrast_entry(primary, dark_surface),
    }

    return {
        "schema_version": "1.0.0",
        "brand_name": clean_name,
        "default_theme": default_theme,
        "mood": mood,
        "source": {"width": src_w, "height": src_h},
        "colors": {
            "primary": _color_entry(primary),
            "secondary": _color_entry(secondary),
            "accent": _color_entry(accent),
            "on_primary": _color_entry(on_primary),
            "on_secondary": _color_entry(on_secondary),
            "on_accent": _color_entry(on_accent),
            "light": {
                "background": _color_entry(light_bg),
                "surface": _color_entry(light_surface),
                "surface_alt": _color_entry(light_surface_alt),
                "ink": _color_entry(light_ink),
                "muted": _color_entry(light_muted),
                "border": _color_entry(light_border),
            },
            "dark": {
                "background": _color_entry(dark_bg),
                "surface": _color_entry(dark_surface),
                "surface_alt": _color_entry(dark_surface_alt),
                "ink": _color_entry(dark_ink),
                "muted": _color_entry(dark_muted),
                "border": _color_entry(dark_border),
            },
        },
        "extracted_palette": extracted_swatches,
        "contrast": contrast_checks,
        "typography": {
            "scale_px": {
                "display": 56,
                "h1": 40,
                "h2": 28,
                "h3": 20,
                "body": 16,
                "caption": 13,
                "eyebrow": 12,
            },
            "line_height": {"tight": 1.12, "normal": 1.45, "relaxed": 1.65},
        },
        "layout": {
            "radius_px": {"sm": 8, "md": 16, "lg": 24, "pill": 999},
            "spacing_px": {"xs": 8, "sm": 16, "md": 24, "lg": 40, "xl": 64},
        },
    }


def _brand_tokens_css(kit):
    c = kit["colors"]
    lt = c["light"]
    dk = c["dark"]
    rad = kit["layout"]["radius_px"]
    sp = kit["layout"]["spacing_px"]
    ts = kit["typography"]["scale_px"]
    lines = [
        f"/* Brand Tokens: {kit['brand_name']} ({kit['mood']}) */",
        ":root {",
        f"  --brand-primary: {c['primary']['hex']};",
        f"  --brand-secondary: {c['secondary']['hex']};",
        f"  --brand-accent: {c['accent']['hex']};",
        f"  --brand-on-primary: {c['on_primary']['hex']};",
        f"  --brand-on-secondary: {c['on_secondary']['hex']};",
        f"  --brand-on-accent: {c['on_accent']['hex']};",
        f"  --brand-bg: {lt['background']['hex']};",
        f"  --brand-surface: {lt['surface']['hex']};",
        f"  --brand-surface-alt: {lt['surface_alt']['hex']};",
        f"  --brand-ink: {lt['ink']['hex']};",
        f"  --brand-muted: {lt['muted']['hex']};",
        f"  --brand-border: {lt['border']['hex']};",
        f"  --brand-radius-sm: {rad['sm']}px;",
        f"  --brand-radius-md: {rad['md']}px;",
        f"  --brand-radius-lg: {rad['lg']}px;",
        f"  --brand-radius-pill: {rad['pill']}px;",
        f"  --brand-space-xs: {sp['xs']}px;",
        f"  --brand-space-sm: {sp['sm']}px;",
        f"  --brand-space-md: {sp['md']}px;",
        f"  --brand-space-lg: {sp['lg']}px;",
        f"  --brand-space-xl: {sp['xl']}px;",
        f"  --brand-text-display: {ts['display']}px;",
        f"  --brand-text-h1: {ts['h1']}px;",
        f"  --brand-text-h2: {ts['h2']}px;",
        f"  --brand-text-body: {ts['body']}px;",
        f"  --brand-text-caption: {ts['caption']}px;",
        "}",
        "",
        '[data-theme="dark"] {',
        f"  --brand-bg: {dk['background']['hex']};",
        f"  --brand-surface: {dk['surface']['hex']};",
        f"  --brand-surface-alt: {dk['surface_alt']['hex']};",
        f"  --brand-ink: {dk['ink']['hex']};",
        f"  --brand-muted: {dk['muted']['hex']};",
        f"  --brand-border: {dk['border']['hex']};",
        "}",
        "",
    ]
    return "\n".join(lines)


def _brand_tokens_dtcg(kit):
    c = kit["colors"]
    return {
        "$description": f"W3C Design Tokens for {kit['brand_name']}",
        "color": {
            "brand": {
                "primary": {"$type": "color", "$value": c["primary"]["hex"]},
                "secondary": {"$type": "color", "$value": c["secondary"]["hex"]},
                "accent": {"$type": "color", "$value": c["accent"]["hex"]},
                "onPrimary": {"$type": "color", "$value": c["on_primary"]["hex"]},
                "onSecondary": {"$type": "color", "$value": c["on_secondary"]["hex"]},
                "onAccent": {"$type": "color", "$value": c["on_accent"]["hex"]},
            },
            "light": {
                k: {"$type": "color", "$value": v["hex"]}
                for k, v in c["light"].items()
            },
            "dark": {
                k: {"$type": "color", "$value": v["hex"]}
                for k, v in c["dark"].items()
            },
        },
        "radius": {
            k: {"$type": "dimension", "$value": f"{v}px"}
            for k, v in kit["layout"]["radius_px"].items()
        },
        "spacing": {
            k: {"$type": "dimension", "$value": f"{v}px"}
            for k, v in kit["layout"]["spacing_px"].items()
        },
        "fontSize": {
            k: {"$type": "dimension", "$value": f"{v}px"}
            for k, v in kit["typography"]["scale_px"].items()
        },
    }


def _render_brand_sheet(kit):
    w, h = 1200, 800
    c = kit["colors"]
    theme_key = kit["default_theme"]
    th = c[theme_key]
    other_th = c["dark" if theme_key == "light" else "light"]

    bg = tuple(th["background"]["rgb"])
    surface = tuple(th["surface"]["rgb"])
    surface_alt = tuple(th["surface_alt"]["rgb"])
    ink = tuple(th["ink"]["rgb"])
    muted = tuple(th["muted"]["rgb"])
    border = tuple(th["border"]["rgb"])
    primary = tuple(c["primary"]["rgb"])
    secondary = tuple(c["secondary"]["rgb"])
    accent = tuple(c["accent"]["rgb"])
    on_primary = tuple(c["on_primary"]["rgb"])
    on_secondary = tuple(c["on_secondary"]["rgb"])

    im = Image.new("RGB", (w, h), bg)
    draw = ImageDraw.Draw(im)

    # Top brand accent strip
    draw.rectangle([0, 0, w, 10], fill=primary)
    draw.rectangle([w - 280, 0, w - 120, 10], fill=secondary)
    draw.rectangle([w - 120, 0, w, 10], fill=accent)

    # Header
    pad = 48
    f_eyebrow = _brand_font(14)
    f_title = _brand_font(36)
    f_sub = _brand_font(16)
    f_label = _brand_font(14)
    f_small = _brand_font(13)

    draw.text((pad, 34), "BRAND SPECIMEN SHEET", font=f_eyebrow, fill=muted)
    title_font, title_lines = _brand_fit_text(kit["brand_name"], 680, 1, 36, 22)
    draw.text((pad, 56), title_lines[0] if title_lines else "Brand System", font=title_font, fill=ink)

    # Right header badges (mood + default theme)
    badge_text = f"{kit['mood'].upper()}  |  {theme_key.upper()}"
    bw = int(f_small.getlength(badge_text)) + 28
    bx = w - pad - bw
    draw.rounded_rectangle([bx, 50, bx + bw, 84], radius=17, fill=surface_alt, outline=border, width=1)
    draw.text((bx + 14, 59), badge_text, font=f_small, fill=ink)

    # Divider
    draw.line([(pad, 114), (w - pad, 114)], fill=border, width=1)

    # Row 1: 6 Color Swatches with Hex + WCAG badge
    draw.text((pad, 130), "COLOR PALETTE & WCAG 2.1 CONTRAST", font=f_eyebrow, fill=muted)
    swatches = [
        ("Primary", primary, tuple(c["on_primary"]["rgb"]), kit["contrast"]["on_primary"]["ratio"]),
        ("Secondary", secondary, tuple(c["on_secondary"]["rgb"]), kit["contrast"]["on_secondary"]["ratio"]),
        ("Accent", accent, tuple(c["on_accent"]["rgb"]), kit["contrast"]["on_accent"]["ratio"]),
        ("Light Surface", tuple(c["light"]["surface"]["rgb"]), tuple(c["light"]["ink"]["rgb"]),
         _contrast_ratio(tuple(c["light"]["ink"]["rgb"]), tuple(c["light"]["surface"]["rgb"]))),
        ("Dark Surface", tuple(c["dark"]["surface"]["rgb"]), tuple(c["dark"]["ink"]["rgb"]),
         _contrast_ratio(tuple(c["dark"]["ink"]["rgb"]), tuple(c["dark"]["surface"]["rgb"]))),
        ("Primary Ink", ink, bg, _contrast_ratio(ink, bg)),
    ]
    gap = 16
    card_w = (w - 2 * pad - gap * 5) // 6
    card_y = 158
    card_h = 204
    for i, (role, col, fg, ratio) in enumerate(swatches):
        x0 = pad + i * (card_w + gap)
        x1 = x0 + card_w
        draw.rounded_rectangle([x0, card_y, x1, card_y + card_h], radius=14, fill=surface, outline=border, width=1)
        draw.rounded_rectangle([x0 + 8, card_y + 8, x1 - 8, card_y + 114], radius=10, fill=col)
        grade = "AAA" if ratio >= 7.0 else ("AA" if ratio >= 4.5 else "AA-L" if ratio >= 3.0 else "LOW")
        chip = f"{grade} {ratio:.1f}:1"
        cw = int(f_small.getlength(chip)) + 14
        draw.rounded_rectangle([x0 + 16, card_y + 82, x0 + 16 + cw, card_y + 104], radius=8, fill=fg)
        draw.text((x0 + 23, card_y + 86), chip, font=f_small, fill=col)
        draw.text((x0 + 12, card_y + 126), role, font=f_label, fill=ink)
        draw.text((x0 + 12, card_y + 150), _rgb_to_hex(col).upper(), font=f_small, fill=muted)
        draw.text((x0 + 12, card_y + 172), f"RGB {col[0]},{col[1]},{col[2]}", font=f_small, fill=muted)

    # Row 2: Left Typography Specimen, Right UI Component & Theme Preview
    row2_y = 392
    col_gap = 24
    col_w = (w - 2 * pad - col_gap) // 2
    col_h = 336

    # Left Card: Typography Hierarchy
    lx0, lx1 = pad, pad + col_w
    draw.rounded_rectangle([lx0, row2_y, lx1, row2_y + col_h], radius=16, fill=surface, outline=border, width=1)
    draw.text((lx0 + 24, row2_y + 20), "TYPOGRAPHY SCALE", font=f_eyebrow, fill=muted)
    draw.line([(lx0 + 24, row2_y + 46), (lx1 - 24, row2_y + 46)], fill=border, width=1)

    draw.text((lx0 + 24, row2_y + 62), "Display 56px", font=_brand_font(40), fill=ink)
    draw.text((lx0 + 24, row2_y + 118), "Heading H1 40px", font=_brand_font(28), fill=ink)
    draw.text((lx0 + 24, row2_y + 160), "Section Heading H2 28px", font=_brand_font(22), fill=primary if _contrast_ratio(primary, surface) >= 3.0 else ink)
    draw.text((lx0 + 24, row2_y + 198), "Body 16px: Crisp, high-contrast copy built for readability", font=_brand_font(16), fill=ink)
    draw.text((lx0 + 24, row2_y + 224), "across social cards, slide decks, and product interfaces.", font=_brand_font(16), fill=muted)

    # Radius / Spacing tokens strip
    draw.line([(lx0 + 24, row2_y + 266), (lx1 - 24, row2_y + 266)], fill=border, width=1)
    draw.text((lx0 + 24, row2_y + 282), "RADII: 8 / 16 / 24 / 999px    SPACING: 8 / 16 / 24 / 40 / 64px", font=f_small, fill=muted)

    # Right Card: Live UI Components & Alternate Theme Preview
    rx0, rx1 = pad + col_w + col_gap, w - pad
    draw.rounded_rectangle([rx0, row2_y, rx1, row2_y + col_h], radius=16, fill=surface, outline=border, width=1)
    draw.text((rx0 + 24, row2_y + 20), "COMPONENTS & SURFACE PREVIEW", font=f_eyebrow, fill=muted)
    draw.line([(rx0 + 24, row2_y + 46), (rx1 - 24, row2_y + 46)], fill=border, width=1)

    # Primary & Secondary buttons
    draw.rounded_rectangle([rx0 + 24, row2_y + 66, rx0 + 204, row2_y + 110], radius=12, fill=primary)
    draw.text((rx0 + 48, row2_y + 79), "Primary Action", font=_brand_font(16), fill=on_primary)

    draw.rounded_rectangle([rx0 + 220, row2_y + 66, rx0 + 392, row2_y + 110], radius=12, fill=secondary)
    draw.text((rx0 + 244, row2_y + 79), "Secondary CTA", font=_brand_font(16), fill=on_secondary)

    draw.rounded_rectangle([rx0 + 408, row2_y + 66, rx1 - 24, row2_y + 110], radius=22, fill=accent)
    draw.text((rx0 + 430, row2_y + 79), "Accent", font=_brand_font(16), fill=tuple(c["on_accent"]["rgb"]))

    # Mini card inside alternate theme
    alt_bg = tuple(other_th["background"]["rgb"])
    alt_surf = tuple(other_th["surface"]["rgb"])
    alt_ink = tuple(other_th["ink"]["rgb"])
    alt_muted = tuple(other_th["muted"]["rgb"])
    alt_border = tuple(other_th["border"]["rgb"])
    alt_label = "DARK MODE PREVIEW" if theme_key == "light" else "LIGHT MODE PREVIEW"

    draw.rounded_rectangle([rx0 + 24, row2_y + 132, rx1 - 24, row2_y + 308], radius=14, fill=alt_bg, outline=alt_border, width=1)
    draw.rounded_rectangle([rx0 + 40, row2_y + 148, rx1 - 40, row2_y + 292], radius=10, fill=alt_surf, outline=alt_border, width=1)
    draw.rounded_rectangle([rx0 + 40, row2_y + 148, rx0 + 48, row2_y + 292], radius=4, fill=primary)
    draw.text((rx0 + 64, row2_y + 162), alt_label, font=f_small, fill=alt_muted)
    draw.text((rx0 + 64, row2_y + 186), f"{kit['brand_name']} Design System", font=_brand_font(22), fill=alt_ink)
    draw.text((rx0 + 64, row2_y + 220), "Verified foreground/background contrast pairs ready for", font=_brand_font(14), fill=alt_muted)
    draw.text((rx0 + 64, row2_y + 240), "CSS custom properties and W3C Design Tokens.", font=_brand_font(14), fill=alt_muted)

    # Footer
    draw.text((pad, h - 42), "Includes brand-kit.json  |  tokens.css  |  tokens.json (W3C DTCG)  |  brand-sheet.png", font=f_small, fill=muted)
    draw.text((w - pad - 180, h - 42), f"Source {kit['source']['width']}x{kit['source']['height']}px", font=f_small, fill=muted)

    buf = io.BytesIO()
    im.save(buf, format="PNG", compress_level=6)
    return buf.getvalue()


def design_brand_extract_kit(image, s, output_dir):
    brand_name = s.get("brand_name", "")
    mode = s.get("mode", "auto")
    kit = _extract_brand_dna(image, brand_name=brand_name, mode=mode)

    entries = {
        "brand-kit.json": (json.dumps(kit, indent=2, sort_keys=False) + "\n").encode("utf-8"),
        "brand-sheet.png": _render_brand_sheet(kit),
        "tokens.css": _brand_tokens_css(kit).encode("utf-8"),
        "tokens.json": (json.dumps(_brand_tokens_dtcg(kit), indent=2, sort_keys=False) + "\n").encode("utf-8"),
    }

    out_path = os.path.join(output_dir, "brand-kit.zip")
    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for name in sorted(entries):
            info = zipfile.ZipInfo(name, date_time=_BRAND_ZIP_DATE)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            zf.writestr(info, entries[name])

    return {
        "path": out_path,
        "format": "zip",
        "props": {
            "brand_name": kit["brand_name"],
            "default_theme": kit["default_theme"],
            "mood": kit["mood"],
            "primary": kit["colors"]["primary"]["hex"],
            "secondary": kit["colors"]["secondary"]["hex"],
            "accent": kit["colors"]["accent"]["hex"],
            "files": sorted(entries),
        },
    }


def _load_brand_kit_from_input(kit_path):
    if zipfile.is_zipfile(kit_path):
        with zipfile.ZipFile(kit_path, "r") as zf:
            if "brand-kit.json" not in zf.namelist():
                raise ValueError("Brand kit archive is missing brand-kit.json")
            data = json.loads(zf.read("brand-kit.json").decode("utf-8"))
            if "colors" not in data or "primary" not in data["colors"]:
                raise ValueError("Invalid brand-kit.json: missing colors.primary")
            return data
    # Otherwise try loading as a reference brand image and extract on the fly
    try:
        im = _open({"path": kit_path})
        im = ImageOps.exif_transpose(im)
        im = _to_8bit(im)
        return _extract_brand_dna(im)
    except Exception as exc:
        raise ValueError(f"kit input must be a brand-kit ZIP archive or a valid image: {exc}") from exc


def _load_brand_source(source_path):
    """Returns (brief_dict, featured_image_or_None)."""
    # Try JSON brief first if extension is .json or file starts with '{'
    ext = os.path.splitext(source_path)[1].lower()
    if ext == ".json":
        with open(source_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            raise ValueError("JSON brief must be a JSON object")
        return (data, None)

    # Try opening as an image
    try:
        im = _open({"path": source_path})
        im = ImageOps.exif_transpose(im)
        im = _to_8bit(im)
        return ({}, im)
    except Exception:
        pass

    # Fallback: try JSON or plain text
    with open(source_path, "r", encoding="utf-8") as f:
        raw = f.read().strip()
    if raw.startswith("{"):
        data = json.loads(raw)
        if isinstance(data, dict):
            return (data, None)
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    brief = {}
    if lines:
        brief["headline"] = lines[0]
    if len(lines) > 1:
        brief["subhead"] = lines[1]
    return (brief, None)


def _paste_featured_image(canvas, draw, featured, box, border_col, surface_col, radius=18):
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    draw.rounded_rectangle([x0, y0, x1, y1], radius=radius, fill=surface_col, outline=border_col, width=2)
    pad = 16
    inner_w, inner_h = max(1, bw - 2 * pad), max(1, bh - 2 * pad)
    rgba = featured.convert("RGBA")
    contained = ImageOps.contain(rgba, (inner_w, inner_h), Image.Resampling.LANCZOS)
    px = x0 + (bw - contained.width) // 2
    py = y0 + (bh - contained.height) // 2
    canvas.paste(contained, (px, py), contained)


def design_brand_apply_kit(source_path, kit_path, s, output_dir):
    kit = _load_brand_kit_from_input(kit_path)
    brief, featured = _load_brand_source(source_path)

    layout = s.get("layout", "social-card")
    if layout not in _BRAND_LAYOUTS:
        raise ValueError(f"Unsupported layout {layout!r}")
    w, h = _BRAND_LAYOUTS[layout]

    theme_req = s.get("theme", "auto")
    theme_key = kit.get("default_theme", "light") if theme_req == "auto" else theme_req
    if theme_key not in ("light", "dark"):
        theme_key = "light"

    c = kit["colors"]
    th = c[theme_key]
    bg = tuple(th["background"]["rgb"])
    surface = tuple(th["surface"]["rgb"])
    surface_alt = tuple(th["surface_alt"]["rgb"])
    ink = tuple(th["ink"]["rgb"])
    muted = tuple(th["muted"]["rgb"])
    border = tuple(th["border"]["rgb"])
    primary = tuple(c["primary"]["rgb"])
    secondary = tuple(c["secondary"]["rgb"])
    accent = tuple(c["accent"]["rgb"])
    on_primary = tuple(c["on_primary"]["rgb"])

    brand_name = _brand_clean_text(kit.get("brand_name") or "Brand System")
    eyebrow = _brand_clean_text(s.get("eyebrow") or brief.get("eyebrow") or brand_name.upper())
    headline = _brand_clean_text(s.get("headline") or brief.get("headline") or f"{brand_name} Visual Identity")
    subhead = _brand_clean_text(s.get("subhead") or brief.get("subhead") or "Consistent typography, accessible contrast, and cohesive brand tokens across every channel.")
    cta = _brand_clean_text(brief.get("cta") or "")
    stats = brief.get("stats") if isinstance(brief.get("stats"), list) else []
    footer_text = _brand_clean_text(brief.get("footer") or f"{brand_name}  |  {c['primary']['hex'].upper()}")

    im = Image.new("RGB", (w, h), bg)
    draw = ImageDraw.Draw(im)

    # Top accent bar + subtle geometric brand decoration
    bar_h = 12
    draw.rectangle([0, 0, w, bar_h], fill=primary)
    draw.rectangle([int(w * 0.72), 0, int(w * 0.88), bar_h], fill=secondary)
    draw.rectangle([int(w * 0.88), 0, w, bar_h], fill=accent)

    # Subtle decorative corner accent shape
    deco_col = _mix_rgb(bg, primary, 0.10 if theme_key == "light" else 0.18)
    deco_col2 = _mix_rgb(bg, accent, 0.08 if theme_key == "light" else 0.14)
    draw.ellipse([w - 260, -110, w + 90, 240], fill=deco_col)
    draw.ellipse([-120, h - 220, 180, h + 80], fill=deco_col2)

    pad = 64 if w >= 1200 else 56

    def draw_eyebrow(x, y):
        f_eb = _brand_font(16)
        ew = int(f_eb.getlength(eyebrow)) + 28
        draw.rounded_rectangle([x, y, x + ew, y + 36], radius=18, fill=surface_alt, outline=border, width=1)
        draw.ellipse([x + 12, y + 13, x + 22, y + 23], fill=primary)
        draw.text((x + 28, y + 9), eyebrow, font=f_eb, fill=ink)
        return y + 54

    def draw_cta(x, y):
        if not cta:
            return y
        f_cta = _brand_font(20)
        cw = int(f_cta.getlength(cta)) + 48
        draw.rounded_rectangle([x, y, x + cw, y + 54], radius=14, fill=primary)
        draw.text((x + 24, y + 15), cta, font=f_cta, fill=on_primary)
        return y + 70

    def draw_stats_row(x0, y0, max_w, count_limit=3):
        items = [st for st in stats[:count_limit] if isinstance(st, dict) and (st.get("value") or st.get("label"))]
        if not items:
            return y0
        gap = 18
        cw = (max_w - gap * (len(items) - 1)) // len(items)
        ch = 116
        for idx, st in enumerate(items):
            sx0 = x0 + idx * (cw + gap)
            sx1 = sx0 + cw
            draw.rounded_rectangle([sx0, y0, sx1, y0 + ch], radius=16, fill=surface, outline=border, width=1)
            draw.rounded_rectangle([sx0, y0 + 18, sx0 + 6, y0 + ch - 18], radius=3, fill=primary if idx == 0 else (secondary if idx == 1 else accent))
            val_txt = _brand_clean_text(st.get("value", ""))
            lbl_txt = _brand_clean_text(st.get("label", ""))
            vf, vlines = _brand_fit_text(val_txt, cw - 36, 1, 34, 18)
            lf, llines = _brand_fit_text(lbl_txt, cw - 36, 2, 15, 12)
            if vlines:
                draw.text((sx0 + 20, y0 + 20), vlines[0], font=vf, fill=ink)
            if llines:
                draw.text((sx0 + 20, y0 + 66), llines[0], font=lf, fill=muted)
        return y0 + ch + 24

    def draw_color_dots_footer():
        fy = h - 54
        draw.line([(pad, fy - 18), (w - pad, fy - 18)], fill=border, width=1)
        f_ft = _brand_font(15)
        draw.text((pad, fy), footer_text, font=f_ft, fill=muted)
        for idx, col in enumerate((primary, secondary, accent)):
            cx = w - pad - (3 - idx) * 26 + 6
            draw.ellipse([cx, fy + 2, cx + 16, fy + 18], fill=col, outline=border, width=1)

    if layout in ("og-banner", "slide"):
        # Widescreen 2-column editorial layout
        is_slide = layout == "slide"
        left_w = int((w - 2 * pad) * (0.56 if featured is not None else 0.62))
        y = pad + (16 if is_slide else 6)
        y = draw_eyebrow(pad, y)

        hf, hlines = _brand_fit_text(headline, left_w, 3, 60 if is_slide else 48, 26)
        line_h = int(hf.size * 1.18)
        for ln in hlines:
            draw.text((pad, y), ln, font=hf, fill=ink)
            y += line_h
        y += 16

        sf, slines = _brand_fit_text(subhead, left_w, 3, 24 if is_slide else 20, 14)
        s_lh = int(sf.size * 1.42)
        for ln in slines:
            draw.text((pad, y), ln, font=sf, fill=muted)
            y += s_lh
        y += 26

        if cta:
            draw_cta(pad, y)

        # Right column: featured image OR stat stack OR brand swatch showcase
        rx0 = pad + left_w + 44
        rx1 = w - pad
        ry0 = pad + 10
        ry1 = h - 96
        if featured is not None:
            _paste_featured_image(im, draw, featured, (rx0, ry0, rx1, ry1), border, surface, radius=20)
        elif stats:
            cur_y = ry0 + 10
            for idx, st in enumerate(stats[:3]):
                if not isinstance(st, dict):
                    continue
                sh = min(132, (ry1 - ry0 - 36) // max(1, min(3, len(stats))))
                draw.rounded_rectangle([rx0, cur_y, rx1, cur_y + sh], radius=16, fill=surface, outline=border, width=1)
                draw.rounded_rectangle([rx0, cur_y + 16, rx0 + 8, cur_y + sh - 16], radius=4,
                                       fill=primary if idx == 0 else (secondary if idx == 1 else accent))
                vf, vlines = _brand_fit_text(st.get("value", ""), rx1 - rx0 - 44, 1, 38, 20)
                lf, llines = _brand_fit_text(st.get("label", ""), rx1 - rx0 - 44, 1, 16, 12)
                if vlines:
                    draw.text((rx0 + 26, cur_y + 18), vlines[0], font=vf, fill=ink)
                if llines:
                    draw.text((rx0 + 26, cur_y + 68), llines[0], font=lf, fill=muted)
                cur_y += sh + 16
        else:
            # Brand palette showcase card
            draw.rounded_rectangle([rx0, ry0, rx1, ry1], radius=20, fill=surface, outline=border, width=1)
            sw_pad = 24
            sw_h = (ry1 - ry0 - sw_pad * 4) // 3
            for idx, (lbl, col, on_col) in enumerate((
                ("PRIMARY", primary, on_primary),
                ("SECONDARY", secondary, tuple(c["on_secondary"]["rgb"])),
                ("ACCENT", accent, tuple(c["on_accent"]["rgb"])),
            )):
                sy0 = ry0 + sw_pad + idx * (sw_h + sw_pad)
                draw.rounded_rectangle([rx0 + sw_pad, sy0, rx1 - sw_pad, sy0 + sw_h], radius=14, fill=col)
                draw.text((rx0 + sw_pad + 18, sy0 + 16), lbl, font=_brand_font(14), fill=on_col)
                draw.text((rx0 + sw_pad + 18, sy0 + 38), _rgb_to_hex(col).upper(), font=_brand_font(22), fill=on_col)

        draw_color_dots_footer()
    else:
        # Vertical / square layout: social-card (1200x1200) or poster (1080x1350)
        is_poster = layout == "poster"
        content_w = w - 2 * pad
        y = pad + 18
        y = draw_eyebrow(pad, y)

        hf, hlines = _brand_fit_text(headline, content_w, 3, 64 if is_poster else 58, 28)
        line_h = int(hf.size * 1.16)
        for ln in hlines:
            draw.text((pad, y), ln, font=hf, fill=ink)
            y += line_h
        y += 20

        sf, slines = _brand_fit_text(subhead, content_w, 3, 24, 15)
        s_lh = int(sf.size * 1.42)
        for ln in slines:
            draw.text((pad, y), ln, font=sf, fill=muted)
            y += s_lh
        y += 32

        bottom_limit = h - (168 if cta else 96)
        if featured is not None and bottom_limit - y >= 200:
            _paste_featured_image(im, draw, featured, (pad, y, w - pad, bottom_limit), border, surface, radius=22)
            y = bottom_limit + 20
        elif stats:
            y = draw_stats_row(pad, y, content_w, count_limit=3)
            # Fill remaining space with a clean brand color showcase bar
            if bottom_limit - y >= 140:
                draw.rounded_rectangle([pad, y + 8, w - pad, bottom_limit], radius=20, fill=surface, outline=border, width=1)
                band_w = (content_w - 64) // 3
                for idx, (lbl, col, on_col) in enumerate((
                    ("PRIMARY", primary, on_primary),
                    ("SECONDARY", secondary, tuple(c["on_secondary"]["rgb"])),
                    ("ACCENT", accent, tuple(c["on_accent"]["rgb"])),
                )):
                    bx0 = pad + 20 + idx * (band_w + 12)
                    draw.rounded_rectangle([bx0, y + 28, bx0 + band_w, bottom_limit - 20], radius=14, fill=col)
                    draw.text((bx0 + 18, y + 46), lbl, font=_brand_font(14), fill=on_col)
                    draw.text((bx0 + 18, y + 70), _rgb_to_hex(col).upper(), font=_brand_font(20), fill=on_col)
                y = bottom_limit + 20
        else:
            # Clean brand composition card
            if bottom_limit - y >= 160:
                draw.rounded_rectangle([pad, y, w - pad, bottom_limit], radius=22, fill=surface, outline=border, width=1)
                band_w = (content_w - 64) // 3
                for idx, (lbl, col, on_col) in enumerate((
                    ("PRIMARY", primary, on_primary),
                    ("SECONDARY", secondary, tuple(c["on_secondary"]["rgb"])),
                    ("ACCENT", accent, tuple(c["on_accent"]["rgb"])),
                )):
                    bx0 = pad + 20 + idx * (band_w + 12)
                    draw.rounded_rectangle([bx0, y + 24, bx0 + band_w, bottom_limit - 24], radius=16, fill=col)
                    draw.text((bx0 + 20, y + 46), lbl, font=_brand_font(15), fill=on_col)
                    draw.text((bx0 + 20, y + 72), _rgb_to_hex(col).upper(), font=_brand_font(24), fill=on_col)
                y = bottom_limit + 20

        if cta:
            draw_cta(pad, h - 140)

        draw_color_dots_footer()

    out_path = os.path.join(output_dir, "image.png")
    im.save(out_path, format="PNG", compress_level=6)
    return {
        "path": out_path,
        "format": "png",
        "props": {
            "width": w,
            "height": h,
            "layout": layout,
            "theme": theme_key,
            "brand_name": brand_name,
        },
    }


NEEDS_PIXELS = (
    "image.geometry.scale",
    "image.geometry.resize",
    "image.geometry.rotate",
    "image.filter.blur",
    "image.filter.sharpen",
)

SPECIAL = (
    "image.compress.web-budget",
    "image.format.convert",
    "image.geometry.slice",
    "image.web.icon-set",
    "image.animated.extract-frames",
    "image.animated.assemble",
    "image.animated.color-adjust",
    "animation.sprite.pack",
    "animation.sprite.unpack",
    "color.profile.inspect",
    "image.analyze.properties",
    "image.analyze.histogram",
    "image.analyze.palette",
    "design.typeset.text-image",
    "design.brand.extract-kit",
    "design.brand.apply-kit",
)


def invoke(params):
    capability = params["capability"].split("@")[0]
    settings = params.get("settings", {})
    output_dir = params["output_dir"]

    if capability == "design.typeset.text-image":
        return {"outputs": {"image": typeset_text_image(params["inputs"]["text"]["path"], settings, output_dir)}}

    if capability == "design.brand.apply-kit":
        return {"outputs": {"image": design_brand_apply_kit(
            params["inputs"]["source"]["path"], params["inputs"]["kit"]["path"], settings, output_dir)}}

    if capability == "image.animated.extract-frames":
        return {"outputs": {"archive": animated_extract_frames(params["inputs"]["image"]["path"], settings, output_dir)}}

    if capability == "image.animated.assemble":
        return {"outputs": {"image": animated_assemble(params["inputs"]["frames"]["path"], settings, output_dir)}}

    if capability == "image.animated.color-adjust":
        return {"outputs": {"image": animated_color_adjust(params["inputs"]["image"]["path"], settings, output_dir)}}

    if capability == "animation.sprite.pack":
        return {"outputs": {"sprite_sheet": sprite_pack(params["inputs"]["frames"]["path"], settings, output_dir)}}

    if capability == "color.profile.inspect":
        return {"outputs": {"info": inspect_color_profile(params["inputs"]["profile"]["path"], output_dir)}}

    if capability == "image.compress.web-budget":
        return {"outputs": {"image": compress_web_budget(params["inputs"]["image"], settings, output_dir)}}

    if capability not in IMAGE_TO_IMAGE and capability not in SPECIAL:
        raise LookupError(capability)
    single_frame = (capability in ("image.format.convert", "animation.sprite.unpack")
                    or capability.startswith("image.geometry."))
    image = _open(params["inputs"]["image"], require_single_frame=single_frame)
    source_format = (image.format or "").lower()
    # The outputs carry no orientation tag, so turn the pixels the way viewers show them.
    image = ImageOps.exif_transpose(image)
    resolution = image.info.pop("resolution", None)
    keeps_depth = capability in KEEPS_16_BIT or capability == "animation.sprite.unpack" or (
        capability == "image.format.convert" and settings["format"] in ("png", "tiff")) or (
        capability == "image.geometry.slice" and settings.get("format", "png") == "png")
    if image.info.pop("png_depth_loss", False) and keeps_depth and capability != "image.analyze.properties":
        raise ValueError("Cannot preserve 16-bit color PNG samples. Convert to 8-bit explicitly before editing.")
    if not keeps_depth:
        image = _to_8bit(image)
    if capability in NEEDS_PIXELS and image.mode in ("RGB", "L") and _has_alpha(image):
        image = image.convert("RGBA" if image.mode == "RGB" else "LA")
    if (image.mode in ("P", "PA", "1") and capability in NEEDS_PIXELS) or (image.mode == "CMYK" and (
            capability in IMAGE_TO_IMAGE and capability != "image.color.convert-profile"
            or capability == "animation.sprite.unpack"
            or capability == "image.geometry.slice" and settings.get("format", "png") != "jpeg"
            or capability == "image.format.convert" and settings["format"] in ("png", "webp"))):
        image = _to_rgb(image)

    if capability in IMAGE_TO_IMAGE:
        result = IMAGE_TO_IMAGE[capability](image, settings)
        # A new canvas starts without the profile. A grid mixes images, so it decides for itself.
        if _rgb_profile(image) and result.mode in ("RGB", "RGBA") and capability != "image.composite.grid":
            result.info.setdefault("icc_profile", _rgb_profile(image))
        fmt = "tiff" if result.mode == "LAB" else "png"
        if resolution and capability == "image.geometry.rotate" and settings["degrees"] % 180:
            # Only a quarter turn that is not cropped again swaps the sides. In between, uneven pixels fit neither way.
            across, down = resolution
            resolution = resolution if across == down else (down, across) if settings["degrees"] % 90 == 0 else None
        return {"outputs": {"image": _save(result, output_dir, fmt, resolution=resolution)}}

    if capability == "image.format.convert":
        return {"outputs": {"image": _save(image, output_dir, settings["format"], settings["quality"], resolution=resolution)}}

    if capability == "image.geometry.slice":
        return {"outputs": {"archive": geometry_slice(image, settings, output_dir, resolution)}}

    if capability == "animation.sprite.unpack":
        return {"outputs": {"frames": sprite_unpack(image, params["inputs"]["atlas"]["path"], output_dir)}}

    if capability == "image.web.icon-set":
        return {"outputs": {"archive": web_icon_set(image, settings, output_dir)}}

    if capability == "image.analyze.properties":
        props = _props(image, source_format)
        props["source_format"] = props.pop("format")
        path = os.path.join(output_dir, "properties.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(props, f, indent=2)
        return {"outputs": {"properties": {"path": path, "format": "json", "props": props}}}

    if capability == "image.analyze.histogram":
        return {"outputs": {"histogram": analyze_histogram(image, output_dir)}}

    if capability == "image.analyze.palette":
        return {"outputs": {"palette": analyze_palette(image, settings, output_dir)}}

    if capability == "design.brand.extract-kit":
        return {"outputs": {"kit": design_brand_extract_kit(image, settings, output_dir)}}

    raise LookupError(capability)


def describe(_params):
    names = list(IMAGE_TO_IMAGE) + list(SPECIAL)
    return {"provider": PROVIDER, "upstream_version": PIL.__version__,
            "bindings": [f"{name}@1" for name in names]}


# ---------------------------------------------------------------- protocol loop

METHODS = {"describe": describe, "invoke": invoke}


def _error(request_id, code, message, fix):
    return {"jsonrpc": "2.0", "id": request_id,
            "error": {"code": -32000, "message": message,
                      "data": {"code": code, "message": message, "fix": fix}}}


def main():
    for line in sys.stdin:
        if not line.strip():
            continue
        request = json.loads(line)
        request_id = request.get("id")
        method = METHODS.get(request.get("method"))
        try:
            if method is None:
                response = _error(request_id, "protocol.unknown-method",
                                  f"unknown method {request.get('method')!r}", "use describe or invoke")
            else:
                response = {"jsonrpc": "2.0", "id": request_id, "result": method(request.get("params") or {})}
        except LookupError as exc:
            response = _error(request_id, "provider.unsupported",
                              f"pillow does not implement {exc}", "check the bindings in machine.yaml")
        except WebPBudgetError as exc:
            response = _error(request_id, "provider.failed", str(exc),
                              "increase max_size_kb or reduce the image dimensions")
        except Exception as exc:  # the provider must never crash the caller
            response = _error(request_id, "provider.failed", f"{type(exc).__name__}: {exc}",
                              "check that the input file is valid and settings are in range")
        sys.stdout.write(json.dumps(response) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
