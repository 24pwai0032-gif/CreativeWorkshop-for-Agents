"""Tests for image.filter.dither in the pillow provider."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

from PIL import Image

ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")


class DitherTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.grad = os.path.join(self.tmp, "grad.png")
        img = Image.new("RGB", (64, 48))
        px = img.load()
        for y in range(48):
            for x in range(64):
                px[x, y] = (int(x * 255 / 63), int(y * 255 / 47), 128)
        img.save(self.grad)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def invoke(self, settings, path=None):
        req = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "invoke",
            "params": {
                "capability": "image.filter.dither@1",
                "settings": settings,
                "inputs": {"image": {"path": path or self.grad, "format": "png"}},
                "output_dir": tempfile.mkdtemp(dir=self.tmp),
            },
        }
        proc = subprocess.run(
            [sys.executable, "-I", ADAPTER],
            input=json.dumps(req) + "\n",
            capture_output=True,
            text=True,
        )
        return json.loads(proc.stdout.splitlines()[0])

    def test_all_methods_produce_exact_palette_colors(self):
        for method in ("floyd-steinberg", "atkinson", "sierra-lite", "bayer-4x4", "bayer-8x8"):
            with self.subTest(method=method):
                resp = self.invoke({"method": method, "palette": "monochrome"})
                out = resp["result"]["outputs"]["image"]
                with Image.open(out["path"]) as im:
                    self.assertEqual(im.size, (64, 48))
                    colors = set(im.convert("RGB").get_flattened_data())
                    self.assertTrue(colors.issubset({(0, 0, 0), (255, 255, 255)}))
                    self.assertEqual(len(colors), 2)

    def test_custom_palette_and_scale_preserve_dimensions(self):
        resp = self.invoke({
            "method": "bayer-4x4",
            "palette": "custom",
            "colors": "#102030, #e0c080, #c03020",
            "scale": 2,
        })
        out = resp["result"]["outputs"]["image"]
        with Image.open(out["path"]) as im:
            self.assertEqual(im.size, (64, 48))
            allowed = {(16, 32, 48), (224, 192, 128), (192, 48, 32)}
            self.assertTrue(set(im.convert("RGB").get_flattened_data()).issubset(allowed))

    def test_preserves_alpha_channel(self):
        rgba_path = os.path.join(self.tmp, "rgba.png")
        img = Image.new("RGBA", (32, 32), (180, 90, 40, 120))
        img.save(rgba_path)
        resp = self.invoke({"method": "floyd-steinberg", "palette": "eink-3"}, path=rgba_path)
        out = resp["result"]["outputs"]["image"]
        with Image.open(out["path"]) as im:
            self.assertEqual(im.mode, "RGBA")
            self.assertEqual(im.getpixel((5, 5))[3], 120)

    def test_rejects_invalid_settings(self):
        for bad in (
            {"method": "invalid"},
            {"palette": "custom", "colors": "#000000"},
            {"palette": "custom", "colors": "#000000, not-a-hex"},
            {"strength": 2.0},
            {"scale": 12},
        ):
            with self.subTest(bad=bad):
                resp = self.invoke(bad)
                self.assertIn("error", resp)


if __name__ == "__main__":
    unittest.main()
