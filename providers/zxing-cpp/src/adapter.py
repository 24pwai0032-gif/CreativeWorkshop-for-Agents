"""ZXing-C++ provider: speaks provider-protocol@1 to read QR codes and barcodes in pictures."""
import json
import os
import re
import sys

import zxingcpp
from PIL import Image, ImageOps

PROVIDER, VERSION = "zxing-cpp", "3.2.3"
SMALL = 800         # pictures up to this size are also read enlarged: their bars can be a pixel wide


def _open(path):
    """The first picture in gray, upright and on white paper: a code on a transparent PNG is black on nothing."""
    with Image.open(path) as image:
        image.load()
        image = ImageOps.exif_transpose(image)
        if image.mode.startswith("I;16"):
            image = image.convert("I").point(lambda value: value / 257).convert("L")
        if image.has_transparency_data:
            image = image.convert("RGBA")
            image = Image.alpha_composite(Image.new("RGBA", image.size, "white"), image)
        return image.convert("L")


def _kind(barcode):
    """QRCode, EAN13 and Code128 as qr-code, ean-13 and code-128."""
    name = str(barcode.format).rsplit(".", 1)[-1].replace(" ", "")
    return re.sub(r"(?<=[a-z])(?=[A-Z0-9])|(?<=[A-Z])(?=[A-Z][a-z])|(?<=[A-Z])(?=[0-9])", "-", name).lower().replace("pdf-417", "pdf417")


def read_codes(path, settings, out_dir):
    image = _open(path)
    width, height = image.size
    found = []
    for scale in (1, 3) if max(image.size) <= SMALL else (1,):
        # A code that fills the picture has no quiet zone, which readers need: give it a white rim.
        rim = max(12, max(image.size) * scale // 25)
        look = ImageOps.expand(image.resize((width * scale, height * scale), Image.Resampling.BICUBIC), rim, 255)
        for barcode in zxingcpp.read_barcodes(look):
            place = barcode.position
            corners = [(max(0, min(width, round((point.x - rim) / scale))), max(0, min(height, round((point.y - rim) / scale))))
                       for point in (place.top_left, place.top_right, place.bottom_right, place.bottom_left)]
            middle = [sum(corner[axis] for corner in corners) / 4 for axis in (0, 1)]
            reach = max(max(corner[axis] for corner in corners) - min(corner[axis] for corner in corners) for axis in (0, 1)) / 2
            kind = _kind(barcode)
            if any(code["type"] == kind and code["text"] == barcode.text
                   and all(abs(sum(corner[axis] for corner in code["corners"]) / 4 - middle[axis]) < reach for axis in (0, 1))
                   for code in found):
                continue        # the same code, seen at another size
            found.append({"type": kind, "text": barcode.text, "corners": [list(corner) for corner in corners]})
    found.sort(key=lambda code: (min(y for _, y in code["corners"]), min(x for x, _ in code["corners"])))
    out = os.path.join(out_dir, "codes.json")
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        json.dump({"width": width, "height": height, "count": len(found), "codes": found}, f, indent=2, ensure_ascii=False)
    return {"codes": {"path": out, "format": "json", "props": {"count": len(found)}}}


HANDLERS = {"image.analyze.codes": read_codes}


def invoke(params):
    capability = params["capability"].split("@")[0]
    if capability not in HANDLERS:
        raise LookupError(capability)
    return {"outputs": HANDLERS[capability](params["inputs"]["image"]["path"], params.get("settings") or {},
                                            params["output_dir"])}


def describe(_params):
    return {"provider": PROVIDER, "upstream_version": VERSION, "bindings": [f"{name}@1" for name in HANDLERS]}


METHODS = {"describe": describe, "invoke": invoke}


def _error(request_id, code, message, fix):
    return {"jsonrpc": "2.0", "id": request_id,
            "error": {"code": -32000, "message": message, "data": {"code": code, "message": message, "fix": fix}}}


def main():
    for line in sys.stdin:
        if not line.strip():
            continue
        request = json.loads(line)
        request_id, method = request.get("id"), METHODS.get(request.get("method"))
        try:
            if method is None:
                response = _error(request_id, "protocol.unknown-method",
                                  f"unknown method {request.get('method')!r}", "use describe or invoke")
            else:
                response = {"jsonrpc": "2.0", "id": request_id, "result": method(request.get("params") or {})}
        except LookupError as exc:
            response = _error(request_id, "provider.unsupported", f"{PROVIDER} does not implement {exc}",
                              "check the bindings in machine.yaml")
        except (OSError, SyntaxError) as exc:
            response = _error(request_id, "input.unreadable", f"the picture cannot be read: {exc}",
                              "save it as JPEG or PNG first")
        except Exception as exc:
            response = _error(request_id, "provider.failed", f"{type(exc).__name__}: {exc}",
                              "check that the file is a valid picture")
        sys.stdout.write(json.dumps(response) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
