"""Provider tests for resvg adapter."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")
SVG = os.path.join(ROOT, "conformance", "fixtures", "vector", "mark.svg")


class ResvgTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def call(self, *requests):
        lines = "".join(json.dumps({"jsonrpc": "2.0", "id": i, **r}) + "\n" for i, r in enumerate(requests))
        env = {**os.environ, "PYTHONUTF8": "1"}
        out = subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=lines, capture_output=True, text=True,
                             encoding="utf-8", env=env).stdout
        return [json.loads(line) for line in out.splitlines()]

    def test_render_svg_at_custom_width(self):
        res = self.call({"method": "invoke", "params": {
            "capability": "vector.render.raster@1", "settings": {"width": 256, "height": 0, "zoom": 1.0},
            "inputs": {"vector": {"path": SVG, "format": "svg"}}, "output_dir": self.tmp,
        }})[0]["result"]["outputs"]["image"]
        self.assertEqual((res["props"]["width"], res["props"]["height"]), (256, 256))
        with open(res["path"], "rb") as f:
            self.assertTrue(f.read(8) == b"\x89PNG\r\n\x1a\n")

    def test_render_svg_sized_in_physical_units(self):
        svg = os.path.join(self.tmp, "units.svg")
        with open(svg, "w", encoding="utf-8") as f:
            f.write('<svg xmlns="http://www.w3.org/2000/svg" width="1in" height="72pt"/>')
        res = self.call({"method": "invoke", "params": {
            "capability": "vector.render.raster@1", "settings": {},
            "inputs": {"vector": {"path": svg, "format": "svg"}}, "output_dir": self.tmp,
        }})[0]["result"]["outputs"]["image"]
        self.assertEqual((res["props"]["width"], res["props"]["height"]), (96, 96))

    def test_oversized_render_is_refused_with_a_message(self):
        svg = os.path.join(self.tmp, "big.svg")
        with open(svg, "w", encoding="utf-8") as f:
            f.write('<svg xmlns="http://www.w3.org/2000/svg" width="8192" height="8192"><rect width="1" height="1"/></svg>')
        res = self.call({"method": "invoke", "params": {
            "capability": "vector.render.raster@1", "settings": {"zoom": 16},
            "inputs": {"vector": {"path": svg}}, "output_dir": self.tmp,
        }})[0]
        self.assertIn("131072x131072", res["error"]["message"])

    def outline(self, font, capability="vector.text.to-path", **settings):
        """Convert an SVG with one word."""
        svg = os.path.join(self.tmp, "text.svg")
        with open(svg, "w", encoding="utf-8") as f:
            f.write(f'<svg xmlns="http://www.w3.org/2000/svg" width="200" height="60"><text y="40" font-size="30"{font}>Out</text></svg>')
        res = self.call({"method": "invoke", "params": {"capability": capability + "@1", "settings": settings,
                         "inputs": {"vector": {"path": svg, "format": "svg"}}, "output_dir": self.tmp}})[0]
        if "error" in res:
            return res["error"]["message"], None
        output = res["result"]["outputs"]["vector"]
        with open(output["path"], encoding="utf-8") as f:
            return f.read(), output["props"]

    def test_text_in_a_font_that_is_not_installed_is_kept(self):
        for capability in ("vector.text.to-path", "vector.svg.normalize"):
            for font in ("", ' font-family="sans-serif"', ' font-family="monospace"', ' font-family="fantasy"', ' font-family="No Such Font"',
                         ' font-family="No Such Font, serif"'):
                with self.subTest(capability=capability, font=font):
                    svg, props = self.outline(font, capability)
                    if props is None:       # a computer without any font
                        self.assertIn("no font is installed", svg)
                        continue
                    self.assertEqual(props["paths"], 1)
                    self.assertGreater(len(svg), 500)
                    warnings = props.get("warnings", [])
                    self.assertEqual(any("No Such Font" in warning for warning in warnings), "No Such" in font)
                    self.assertEqual(len(warnings), int("No Such" in font))

    def test_the_default_font_can_be_a_kind_of_font(self):
        for kind in ("sans-serif", "monospace", "serif"):
            by_default, props = self.outline("", default_font=kind)
            if props is not None:
                self.assertEqual(by_default, self.outline(f' font-family="{kind}"')[0])
        _, props = self.outline("", default_font="No Such Font")
        if props is not None:
            self.assertEqual((props["paths"], props["warnings"]), (1, ['Font not installed, another one is used: "No Such Font"']))

    def test_render_reports_unavailable_relative_images_in_the_reply(self):
        present = os.path.join(self.tmp, "ok image.png")
        shutil.copyfile(os.path.join(ROOT, "conformance", "fixtures", "image", "landscape.png"), present)
        svg = os.path.join(self.tmp, "card.svg")
        with open(svg, "w", encoding="utf-8") as f:
            f.write(
                '<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="10" height="10">'
                '<image href="ok%20image.png?v=2" width="1" height="1"/>'
                '<image href="missing.png" width="1" height="1"/>'
                '<image href="missing.png" width="1" height="1"/>'
                '<filter id="filter"><feImage xlink:href="also_missing.png"/></filter>'
                '<image href="https://example.com/a.png"/>'
                '<image href="//example.com/a.png"/>'
                '<image href="data:image/png;base64,AA=="/>'
                '<image href="#fragment"/>'
                '<image href="%2e%2e/outside.png"/>'
                '</svg>'
            )
        result = self.call({"method": "invoke", "params": {
            "capability": "vector.render.raster@1", "settings": {},
            "inputs": {"vector": {"path": svg}}, "output_dir": self.tmp,
        }})[0]["result"]["outputs"]["image"]
        self.assertTrue(os.path.isfile(result["path"]))
        self.assertEqual(result["props"]["warnings"], [
            "Missing linked SVG image: 'missing.png'",
            "Missing linked SVG image: 'also_missing.png'",
        ])


if __name__ == "__main__":
    unittest.main()
