"""Provider tests for fontTools adapter."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

from fontTools.feaLib.builder import addOpenTypeFeaturesFromString
from fontTools.fontBuilder import FontBuilder
from fontTools.pens.t2CharStringPen import T2CharStringPen
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.ttLib import TTFont

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")
FONT = os.path.join(ROOT, "conformance", "fixtures", "font", "sample.ttf")


class FontToolsTests(unittest.TestCase):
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

    def invoke(self, cap, font_path=FONT, settings=None):
        out_dir = tempfile.mkdtemp(dir=self.tmp)
        fmt = os.path.splitext(font_path)[1].lstrip(".")
        return self.call({"method": "invoke", "params": {
            "capability": cap, "settings": settings or {},
            "inputs": {"font": {"path": font_path, "format": fmt}}, "output_dir": out_dir,
        }})[0]

    def test_web_and_desktop_roundtrip(self):
        web = self.invoke("font.convert.web@1", settings={"format": "woff2"})["result"]["outputs"]["font"]
        self.assertEqual(web["format"], "woff2")
        desk = self.invoke("font.convert.desktop@1", font_path=web["path"])["result"]["outputs"]["font"]
        self.assertEqual(desk["format"], "ttf")

    def test_static_instance_pins_unspecified_axes_at_defaults(self):
        path = os.path.join(self.tmp, "variable.ttf")
        with TTFont(FONT) as font:
            builder = FontBuilder(font=font)
            builder.setupFvar([("wght", 100, 400, 900, "Weight"), ("wdth", 50, 100, 150, "Width")], [])
            builder.setupGvar({})
            builder.save(path)
        result = self.invoke("font.instance.static@1", path, {"axes": "wght=700"})["result"]["outputs"]["font"]
        with TTFont(result["path"]) as static:
            self.assertNotIn("fvar", static)
            self.assertEqual(static["OS/2"].usWeightClass, 700)

    def test_static_instance_rejects_unusable_axes(self):
        path = os.path.join(self.tmp, "variable.ttf")
        with TTFont(FONT) as font:
            builder = FontBuilder(font=font)
            builder.setupFvar([("wdth", 50, 100, 150, "Width")], [])
            builder.setupGvar({})
            builder.save(path)
        for axes, message in (("WDTH=80", "no axis WDTH"), ("wdth:80", "axis=value"), ("80", "axis=value")):
            with self.subTest(axes=axes):
                response = self.invoke("font.instance.static@1", path, {"axes": axes})
                self.assertIn(message, response["error"]["message"])
        self.assertIn("result", self.invoke("font.instance.static@1", path))

    def variable(self, axes, instances=(), names=()):
        path = os.path.join(self.tmp, "named.ttf")
        with TTFont(FONT) as font:
            builder = FontBuilder(font=font)
            builder.setupNameTable({"familyName": "Demo", "styleName": "Regular"})
            for name_id, language, text in names:
                font["name"].setName(text, name_id, 3, 1, language)
            builder.setupFvar(axes, [{"location": place, "stylename": style} for style, place in instances])
            builder.setupGvar({})
            builder.save(path)
        return path

    def test_static_instances_are_named_for_their_style(self):
        path = self.variable(
            [("wght", 100, 400, 900, "Weight"), ("wdth", 50, 100, 150, "Width")],
            [("Bold", {"wght": 700, "wdth": 100}), ("Light Italic", {"wght": 300, "wdth": 100}),
             ("Condensed Bold", {"wght": 700, "wdth": 50})],
            [(1, 0x411, "Old Name"), (25, 0x409, "DemoVariable")])
        for axes, linked, style, ps in (
                ("wght=700", ("Demo", "Bold"), "Bold", "Demo-Bold"),
                ("wght=300", ("Demo Light", "Italic"), "Light Italic", "Demo-LightItalic"),
                ("wght=700,wdth=50", ("Demo Condensed Bold", "Regular"), "Condensed Bold", "Demo-CondensedBold"),
                ("wght=650", ("Demo wght650", "Regular"), "wght650", "Demo-wght650")):
            with self.subTest(axes=axes):
                result = self.invoke("font.instance.static@1", path, {"axes": axes})["result"]["outputs"]["font"]
                with TTFont(result["path"]) as font:
                    name = font["name"].getDebugName
                    self.assertEqual((name(1), name(2)), linked)     # the four styles every app can group
                    self.assertEqual((name(16), name(17), name(4), name(6)), ("Demo", style, f"Demo {style}", ps))
                    self.assertNotIn("Old Name", {record.toUnicode() for record in font["name"].names})
                    self.assertIsNone(name(25))
                    self.assertEqual(bool(font["OS/2"].fsSelection & 1 << 5), linked[1] == "Bold")
                    self.assertEqual(bool(font["head"].macStyle & 0b10), linked[1] == "Italic")
                meta = self.invoke("font.inspect.metadata@1", result["path"])["result"]["outputs"]["metadata"]
                self.assertEqual(meta["props"]["family"], "Demo")

    def test_a_static_instance_at_the_default_keeps_its_names(self):
        path = self.variable([("wght", 100, 400, 900, "Weight")], [("Book", {"wght": 400})])
        result = self.invoke("font.instance.static@1", path)["result"]["outputs"]["font"]
        with TTFont(result["path"]) as font:
            self.assertEqual([font["name"].getDebugName(i) for i in (1, 2)], ["Demo", "Regular"])

    def test_static_instance_refuses_what_the_font_cannot_do(self):
        path = self.variable([("wght", 300, 400, 700, "Weight")])
        for font, axes, message in ((path, "wght=900", "wght goes from 300 to 700"),
                                    (path, "wght=nan", "wght goes from 300 to 700"),
                                    (FONT, "wght=700", "not a variable font")):
            with self.subTest(axes=axes, font=font):
                response = self.invoke("font.instance.static@1", font, {"axes": axes})
                self.assertIn(message, response["error"]["message"])

    def test_the_default_weight_works_when_the_font_starts_heavier(self):
        path = self.variable([("wght", 500, 600, 900, "Weight")], [("Medium", {"wght": 500})])
        result = self.invoke("font.instance.static@1", path, {"axes": "wght=400"})["result"]["outputs"]["font"]
        with TTFont(result["path"]) as font:
            self.assertEqual((font["OS/2"].usWeightClass, font["name"].getDebugName(17)), (500, "Medium"))

    def test_outline_conversion_keeps_names_metrics_and_features(self):
        path = os.path.join(self.tmp, "featured.ttf")
        with TTFont(FONT) as font:
            font["name"].setName("Test license", 13, 3, 1, 0x409)
            first = font.getGlyphOrder()[1]
            FontBuilder(font=font).addOpenTypeFeatures(f"feature kern {{ pos {first} {first} -20; }} kern;")
            font.save(path)
            ascent = font["OS/2"].usWinAscent
        for target in ("otf", "ttf"):
            path = self.invoke("font.convert.outlines@1", path, {"target": target})["result"]["outputs"]["font"]["path"]
            with TTFont(path) as converted:
                self.assertEqual("CFF " in converted, target == "otf")
                self.assertIn("GPOS", converted)
                self.assertEqual(converted["name"].getDebugName(13), "Test license")
                self.assertEqual(converted["OS/2"].usWinAscent, ascent)

    def test_coverage_lists_every_codepoint(self):
        path = os.path.join(self.tmp, "many.ttf")
        with TTFont(FONT) as font:
            font.getBestCmap().update(dict.fromkeys(range(0x400, 0x500), "A"))
            font.save(path)
        coverage = self.invoke("font.inspect.coverage@1", path)["result"]["outputs"]["coverage"]
        with open(coverage["path"], encoding="utf-8") as f:
            report = json.load(f)
        self.assertEqual(len(report["codepoints_hex"]), report["codepoint_count"])
        self.assertEqual(report["sample_checked"], "ABC")

    def test_subset_of_an_otf_font_is_named_otf(self):
        otf = self.invoke("font.convert.outlines@1", settings={"target": "otf"})["result"]["outputs"]["font"]["path"]
        for source, expected in ((otf, "otf"), (FONT, "ttf")):
            font = self.invoke("font.subset.characters@1", source, {"text": "A", "format": "ttf"})["result"]["outputs"]["font"]
            self.assertEqual((font["format"], os.path.splitext(font["path"])[1]), (expected, f".{expected}"))

    def test_subset_refuses_letters_the_font_does_not_have(self):
        for settings, message in (({"text": "A\u4f60B\u597d"}, "does not have these characters: '\u4f60\u597d'"),
                                  ({"text": "A\ue000"}, "does not have these characters: " + repr("\ue000")),
                                  ({"text": "", "unicodes": "U+4E00-4EFF"}, "none of the characters"),
                                  ({"text": "", "unicodes": ""}, "none of the characters")):
            with self.subTest(settings=settings):
                response = self.invoke("font.subset.characters@1", settings=settings)
                self.assertIn(message, response["error"]["message"])

    def test_subset_allows_line_breaks_and_gaps_in_ranges(self):
        for settings in ({"text": "A\r\n\tB\ufe0f\u200d"}, {"text": "A", "unicodes": "U+0041-4EFF"}):
            with self.subTest(settings=settings):
                self.assertIn("result", self.invoke("font.subset.characters@1", settings=settings))

    def test_rename_leaves_no_old_names(self):
        path = os.path.join(self.tmp, "localized.ttf")
        with TTFont(FONT) as font:
            font["name"].setName("Old Name", 1, 1, 0, 0)
            font["name"].setName("Old Name", 4, 3, 1, 0x411)
            for name_id in (3, 21, 25):
                font["name"].setName("Old Name", name_id, 3, 1, 0x409)
            font.save(path)
        renamed = self.invoke("font.edit.rename@1", path, {"family": "New", "style": "Bold"})["result"]["outputs"]["font"]
        with TTFont(renamed["path"]) as font:
            names = {r.toUnicode() for r in font["name"].names if r.nameID in (1, 3, 4, 21, 25)}
        self.assertEqual(names, {"New", "New Bold", "New-Bold"})

    def test_rename_reaches_the_names_inside_postscript_outlines(self):
        otf = self.invoke("font.convert.outlines@1", settings={"target": "otf"})["result"]["outputs"]["font"]["path"]
        for family, ps, full, inner in (
                ("New", "New-Bold", "New Bold", "New"),
                ("Zo\u00eb Sans", "ZoSans7eceb023-Bold", "Zo\u00eb Sans Bold", "Zo\u00eb Sans"),
                ("\u062e\u0648\u0634", "Font80d781c8-Bold", "Font80d781c8-Bold", "Font80d781c8-Bold")):
            with self.subTest(family=family):
                renamed = self.invoke("font.edit.rename@1", otf, {"family": family, "style": "Bold"})
                with TTFont(renamed["result"]["outputs"]["font"]["path"]) as font:
                    cff = font["CFF "].cff
                    self.assertEqual((cff.fontNames, cff[0].FullName, cff[0].FamilyName), ([ps], full, inner))
                    self.assertEqual(font["name"].getDebugName(6), ps)
                    self.assertEqual(font["name"].getDebugName(1), family)
                    self.assertEqual(len(cff[0].CharStrings), len(font.getGlyphOrder()))

    def test_postscript_names_are_valid_and_tell_fonts_apart(self):
        named = [("\u6b22\u8fce", "Regular"), ("\u4f60\u597d", "Regular"), ("New", "\u7c97\u4f53"), ("New", "Regular"),
                 ("\u0416-1", "\u041a\u0443\u0440\u0441\u0438\u0432"), ("\u0416" * 200, "Bold" * 40)]
        found = set()
        for family, style in named:
            renamed = self.invoke("font.edit.rename@1", settings={"family": family, "style": style})
            with TTFont(renamed["result"]["outputs"]["font"]["path"]) as font:
                ps, unique = (font["name"].getDebugName(i) for i in (6, 3))
            self.assertRegex(ps, r"^[A-Za-z0-9][A-Za-z0-9-]{0,62}$")
            found.add((ps, unique))
        self.assertEqual(len({ps for ps, _ in found}), len(named))
        self.assertEqual(len({unique for _, unique in found}), len(named))

    def test_fonts_named_in_another_script_can_change_outlines(self):
        path = self.invoke("font.edit.rename@1", settings={"family": "\u6b22\u8fce", "style": "Regular"})
        for target in ("otf", "ttf"):
            path = path["result"]["outputs"]["font"]["path"]
            path = self.invoke("font.convert.outlines@1", path, {"target": target})
            with TTFont(path["result"]["outputs"]["font"]["path"]) as font:
                self.assertEqual(font["name"].getDebugName(1), "\u6b22\u8fce")
                self.assertTrue(font["name"].getDebugName(6).isascii())

    def test_metadata_coverage_rename_subset_and_svg(self):
        meta = self.invoke("font.inspect.metadata@1")["result"]["outputs"]["metadata"]
        self.assertGreater(meta["props"]["glyph_count"], 3)

        cov = self.invoke("font.inspect.coverage@1", settings={"text": "ABC"})["result"]["outputs"]["coverage"]
        self.assertTrue(cov["props"]["all_covered"])

        renamed = self.invoke("font.edit.rename@1", settings={"family": "Studio Sans", "style": "Bold"})["result"]["outputs"]["font"]
        meta2 = self.invoke("font.inspect.metadata@1", font_path=renamed["path"])["result"]["outputs"]["metadata"]
        self.assertEqual(meta2["props"]["family"], "Studio Sans")

        sub = self.invoke("font.subset.characters@1", settings={"text": "A", "unicodes": "", "format": "woff2"})["result"]["outputs"]["font"]
        self.assertLess(sub["props"]["glyphs_after"], sub["props"]["glyphs_before"])

        svg = self.invoke("font.convert.glyphs-to-svg@1", settings={"text": "AB"})["result"]["outputs"]["vector"]
        with open(svg["path"], encoding="utf-8") as f:
            self.assertIn("<path", f.read())
        boxes = self.invoke("font.convert.glyphs-to-svg@1", settings={"text": "A\u4f60B\u597d"})
        self.assertIn("does not have these characters: '\u4f60\u597d'", boxes["error"]["message"])

        static = self.invoke("font.instance.static@1")["result"]["outputs"]["font"]
        self.assertTrue(os.path.isfile(static["path"]))

    def drawn(self, name, letters, grid=1000, curves="ttf", fea="", axes=None):
        """A small font: every character is a box as wide as the number given for it."""
        names = {char: f"g{ord(char):04X}" for char in letters}
        order = [".notdef", *names.values()]
        builder = FontBuilder(grid, isTTF=curves == "ttf")
        builder.setupGlyphOrder(order)
        builder.setupCharacterMap({ord(char): glyph for char, glyph in names.items()})
        widths = {".notdef": grid // 2, **{names[char]: width for char, width in letters.items()}}
        shapes = {}
        for glyph, width in widths.items():
            pen = TTGlyphPen(None) if curves == "ttf" else T2CharStringPen(width, None)
            pen.moveTo((0, 0))
            for point in ((0, grid // 2), (width, grid // 2), (width, 0)):
                pen.lineTo(point)
            pen.closePath()
            shapes[glyph] = pen.glyph() if curves == "ttf" else pen.getCharString()
        if curves == "ttf":
            builder.setupGlyf(shapes)
        else:
            builder.setupCFF("Boxes", {}, shapes, {})
        builder.setupHorizontalMetrics({glyph: (width, 0) for glyph, width in widths.items()})
        builder.setupHorizontalHeader(ascent=grid * 8 // 10, descent=-grid // 5)
        builder.setupOS2(sTypoAscender=grid * 8 // 10, usWinAscent=grid, usWinDescent=grid // 5)
        builder.setupNameTable({"familyName": name, "styleName": "Regular"})
        builder.setupPost()
        if fea:
            addOpenTypeFeaturesFromString(builder.font, fea)
        if axes:
            builder.setupFvar(axes, [])
        path = os.path.join(self.tmp, f"{name}.{curves}")
        builder.save(path)
        return path

    def combine(self, font, other, **settings):
        out_dir = tempfile.mkdtemp(dir=self.tmp)
        reply = self.call({"method": "invoke", "params": {
            "capability": "font.merge.combine@1", "settings": settings, "output_dir": out_dir,
            "inputs": {"font": {"path": font}, "other": {"path": other}}}})[0]
        return reply["result"]["outputs"]["font"] if "result" in reply else reply["error"]["message"]

    def widths(self, path):
        with TTFont(path) as font:
            return {chr(code): font["hmtx"][glyph][0] * 1000 / font["head"].unitsPerEm
                    for code, glyph in font.getBestCmap().items()}

    def test_combine_adds_only_what_the_main_font_lacks(self):
        latin = self.drawn("Latin", {"A": 600, "1": 500})
        urdu = self.drawn("Urdu", {"A": 111, "1": 222, "\u067e": 700, "\u06cc": 800})
        made = self.combine(latin, urdu)
        self.assertEqual(made["props"]["added_characters"], 2)
        self.assertEqual(self.widths(made["path"]), {"A": 600, "1": 500, "\u067e": 700, "\u06cc": 800})
        with TTFont(made["path"]) as font:
            self.assertEqual(font["name"].getDebugName(1), "Latin")

    def test_combine_joins_different_grids_and_curves(self):
        latin = self.drawn("Latin", {"A": 600})
        greek = self.drawn("Greek", {"\u03b1": 1024}, grid=2048, curves="otf")
        for scale, width in ((1, 500), (1.5, 750)):
            made = self.combine(latin, greek, scale=scale)
            self.assertAlmostEqual(self.widths(made["path"])["\u03b1"], width, delta=1)
            self.assertEqual(self.widths(made["path"])["A"], 600)
        widths = self.widths(self.combine(greek, latin)["path"])
        self.assertEqual({char: round(width) for char, width in widths.items()}, {"A": 600, "\u03b1": 500})

    def test_combine_keeps_joining_letters_of_both_scripts(self):
        latin = self.drawn("Latin", {"f": 300, "i": 200, "\ufb01": 450}, fea="feature liga { sub g0066 g0069 by gFB01; } liga;")
        arabic = self.drawn("Arabic", {"\u0628": 700, "\ufe91": 300}, fea="languagesystem arab dflt;\n"
                            "feature init { script arab; sub g0628 by gFE91; } init;")
        with TTFont(self.combine(latin, arabic)["path"]) as font:
            features = {record.FeatureTag for record in font["GSUB"].table.FeatureList.FeatureRecord}
            scripts = {record.ScriptTag for record in font["GSUB"].table.ScriptList.ScriptRecord}
        self.assertLessEqual({"liga", "init"}, features)
        self.assertIn("arab", scripts)

    def test_combine_settings(self):
        latin = self.drawn("Latin", {"A": 600})
        mixed = self.drawn("Mixed", {"\u0628": 700, "\u03b1": 400})
        made = self.combine(latin, mixed, unicodes="U+0600-06FF", family="House Font", format="woff2")
        self.assertEqual(set(self.widths(made["path"])), {"A", "\u0628"})
        with TTFont(made["path"]) as font:
            self.assertEqual((font.flavor, font["name"].getDebugName(1)), ("woff2", "House Font"))

    def test_combine_says_why_it_cannot_work(self):
        latin = self.drawn("Latin", {"A": 600})
        self.assertIn("nothing to add", self.combine(latin, latin))
        self.assertIn("must look like", self.combine(latin, self.drawn("More", {"B": 5}), unicodes="arabic"))
        variable = self.drawn("Flex", {"B": 500}, axes=[("wght", 100, 400, 900, "Weight")])
        self.assertIn("font.instance.static", self.combine(latin, variable))


if __name__ == "__main__":
    unittest.main()
