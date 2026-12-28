"""Provider tests for ImageHash adapter."""
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile

from PIL import ExifTags, Image, ImageDraw, ImageOps

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")
IMG = os.path.join(ROOT, "conformance", "fixtures", "image", "landscape.png")


class ImageHashTests(unittest.TestCase):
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

    def find_duplicates(self, entries, **settings):
        source = os.path.join(self.tmp, "photos.zip")
        with zipfile.ZipFile(source, "w") as archive:
            for name, data in entries:
                archive.writestr(name, data)
        reply = self.call({"method": "invoke", "params": {
            "capability": "image.analyze.duplicates@1", "settings": settings,
            "inputs": {"archive": {"path": source}}, "output_dir": self.tmp}})[0]
        self.assertNotIn("error", reply)
        with open(reply["result"]["outputs"]["report"]["path"], encoding="utf-8") as f:
            return json.load(f)

    def photo(self, image, fmt="PNG", **options):
        data = io.BytesIO()
        image.save(data, format=fmt, **options)
        return data.getvalue()

    def test_duplicates_distinguish_exact_copies_from_smaller_exports(self):
        with Image.open(IMG) as source:
            im = source.convert("RGB")
        original = self.photo(im)
        small = self.photo(im.resize((im.width // 2, im.height // 2)), "JPEG", quality=90)
        entries = [("web.jpg", small), ("a/original.png", original), ("b/copy.png", original),
                   ("broken.jpg", b"broken"), ("notes.txt", b"hello")]
        report = self.find_duplicates(entries)
        self.assertEqual(report, self.find_duplicates(list(reversed(entries))))
        group, = report["groups"]
        self.assertEqual(group["reference"], "a/original.png")
        self.assertEqual([(m["file"], m["match"]) for m in group["matches"]],
                         [("b/copy.png", "identical"), ("web.jpg", "similar")])
        self.assertEqual(report["skipped"], ["broken.jpg", "notes.txt"])
        self.assertEqual(report["images"], 3)

    def test_skips_animations_and_documents_in_a_photo_collection(self):
        still = Image.new("RGB", (16, 16), "red")
        moving = self.photo(still, "GIF", save_all=True, append_images=[Image.new("RGB", still.size, "blue")])
        report = self.find_duplicates([("still.png", self.photo(still)), ("animation.gif", moving),
                                       ("drawing.eps", self.photo(still, "EPS"))])
        self.assertEqual(report["skipped"], ["animation.gif", "drawing.eps"])
        self.assertEqual(report["unique"], ["still.png"])

    def test_duplicates_use_visible_color_and_orientation(self):
        red = self.photo(Image.new("RGB", (64, 64), "red"))
        blue = self.photo(Image.new("RGB", (64, 64), "blue"))
        with Image.open(IMG) as im:
            exif = Image.Exif()
            exif[ExifTags.Base.Orientation] = 6
            tagged = self.photo(im, exif=exif)
            upright = self.photo(im.transpose(Image.Transpose.ROTATE_270))
        report = self.find_duplicates([("red.png", red), ("blue.png", blue),
                                       ("a.png", tagged), ("b.png", upright)])
        group, = report["groups"]
        self.assertEqual(group["reference"], "a.png")
        self.assertEqual([m["file"] for m in group["matches"]], ["b.png"])
        self.assertEqual(report["unique"], ["blue.png", "red.png"])

    def test_perceptual_hashes(self):
        res = self.call({"method": "invoke", "params": {
            "capability": "image.analyze.perceptual-hash@1", "settings": {"hash_size": 8},
            "inputs": {"image": {"path": IMG, "format": "png"}}, "output_dir": self.tmp,
        }})[0]["result"]["outputs"]["hashes"]
        for key in ("phash", "dhash", "ahash", "whash"):
            self.assertEqual(len(res["props"][key]), 16)

    def test_transparent_images_hash_their_visible_shape(self):
        hashes = []
        for name, box in (("left", (4, 4, 28, 28)), ("right", (36, 36, 60, 60))):
            path = os.path.join(self.tmp, f"{name}.png")
            im = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
            ImageDraw.Draw(im).ellipse(box, fill=(0, 0, 0, 255))
            im.save(path)
            res = self.call({"method": "invoke", "params": {
                "capability": "image.analyze.perceptual-hash@1", "settings": {},
                "inputs": {"image": {"path": path, "format": "png"}}, "output_dir": self.tmp,
            }})[0]["result"]["outputs"]["hashes"]["props"]
            hashes.append(res["phash"])
        self.assertNotEqual(hashes[0], hashes[1])

    def test_tagged_photo_hashes_like_its_upright_copy(self):
        tagged, upright = os.path.join(self.tmp, "tagged.png"), os.path.join(self.tmp, "upright.png")
        exif = Image.Exif()
        exif[ExifTags.Base.Orientation] = 6
        with Image.open(IMG) as im:
            im.save(tagged, exif=exif)
        with Image.open(tagged) as im:
            ImageOps.exif_transpose(im).save(upright)
        first, second = (res["result"]["outputs"]["hashes"]["props"] for res in self.call(*({
            "method": "invoke", "params": {
                "capability": "image.analyze.perceptual-hash@1", "settings": {},
                "inputs": {"image": {"path": path, "format": "png"}}, "output_dir": self.tmp,
            }} for path in (tagged, upright))))
        self.assertEqual(first, second)

    def test_16_bit_grayscale_hashes_like_its_8_bit_copy(self):
        def hashes(image, **save):
            path = os.path.join(self.tmp, "gray.png")
            image.save(path, **save)
            return self.call({"method": "invoke", "params": {
                "capability": "image.analyze.perceptual-hash@1", "settings": {},
                "inputs": {"image": {"path": path, "format": "png"}}, "output_dir": self.tmp,
            }})[0]["result"]["outputs"]["hashes"]["props"]

        gray = Image.linear_gradient("L").rotate(90)
        deep = gray.convert("I").point(lambda value: value * 257).convert("I;16")
        self.assertEqual(hashes(deep), hashes(gray))

        # one 16-bit value marked transparent, against the same hole in 8-bit
        keyed, holed = deep.copy(), gray.convert("LA")
        keyed.paste(Image.new("I;16", (128, 256), 1), (0, 0))
        holed.paste((0, 0), (0, 0, 128, 256))
        self.assertEqual(hashes(keyed, transparency=1), hashes(holed))

    def test_invalid_wavelet_grid_lists_supported_sizes(self):
        res = self.call({"method": "invoke", "params": {
            "capability": "image.analyze.perceptual-hash@1", "settings": {"hash_size": 12},
            "inputs": {"image": {"path": IMG, "format": "png"}}, "output_dir": self.tmp,
        }})[0]
        self.assertIn("4, 8, 16", res["error"]["message"])


if __name__ == "__main__":
    unittest.main()
