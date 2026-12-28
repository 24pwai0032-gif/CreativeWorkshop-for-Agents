"""Provider tests for qpdf adapter."""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unittest

import pikepdf

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")
SAMPLE_PDF = os.path.join(ROOT, "conformance", "fixtures", "document", "sample.pdf")


class QpdfTests(unittest.TestCase):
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

    def test_repair_and_flatten(self):
        rep = self.call({"method": "invoke", "params": {
            "capability": "document.pdf.repair@1", "settings": {"linearize": True},
            "inputs": {"document": {"path": SAMPLE_PDF, "format": "pdf"}}, "output_dir": self.tmp,
        }})[0]["result"]["outputs"]["document"]
        self.assertEqual(rep["props"]["pages"], 2)

        flt = self.call({"method": "invoke", "params": {
            "capability": "document.pdf.flatten@1", "settings": {},
            "inputs": {"document": {"path": SAMPLE_PDF, "format": "pdf"}}, "output_dir": self.tmp,
        }})[0]["result"]["outputs"]["document"]
        self.assertEqual(flt["props"]["pages"], 2)

    def test_crop_selected_pages_retains_pdf_contents(self):
        out = self.call({"method": "invoke", "params": {
            "capability": "document.pdf.crop@1", "settings": {"left": 10, "bottom": 20, "right": 400, "top": 500, "pages": "2"},
            "inputs": {"document": {"path": SAMPLE_PDF, "format": "pdf"}}, "output_dir": self.tmp,
        }})[0]["result"]["outputs"]["document"]
        with pikepdf.open(out["path"]) as pdf:
            self.assertEqual(len(pdf.pages), 2)
            self.assertEqual(list(map(float, pdf.pages[1].CropBox)), [10, 20, 400, 500])
            self.assertEqual(list(map(float, pdf.pages[0].get("/CropBox", pdf.pages[0].MediaBox))),
                             list(map(float, pdf.pages[0].MediaBox)))
            self.assertTrue(pdf.pages[1].obj.get("/Contents"))

    def test_crop_is_repeatable(self):
        def save():
            response = self.call({"method": "invoke", "params": {
                "capability": "document.pdf.crop@1", "settings": {"left": 12, "pages": "odd"},
                "inputs": {"document": {"path": SAMPLE_PDF, "format": "pdf"}},
                "output_dir": tempfile.mkdtemp(dir=self.tmp),
            }})[0]
            with open(response["result"]["outputs"]["document"]["path"], "rb") as f:
                return f.read()

        self.assertEqual(save(), save())

    def test_crop_defaults_to_each_page_boundary(self):
        out = self.call({"method": "invoke", "params": {
            "capability": "document.pdf.crop@1", "settings": {},
            "inputs": {"document": {"path": SAMPLE_PDF, "format": "pdf"}}, "output_dir": self.tmp,
        }})[0]["result"]["outputs"]["document"]
        with pikepdf.open(out["path"]) as pdf:
            self.assertEqual(list(map(float, pdf.pages[0].CropBox)), list(map(float, pdf.pages[0].MediaBox)))

    def test_crop_rejects_invalid_bounds_and_page_selection(self):
        for settings, expected in (({"left": 5, "bottom": 5, "right": 5, "top": 10}, "crop rectangle"),
                                   ({"left": 0, "bottom": 0, "right": 9999, "top": 10}, "exceeds page"),
                                   ({"left": 0, "bottom": 0, "right": 10, "top": 10, "pages": "9"}, "invalid page")):
            response = self.call({"method": "invoke", "params": {
                "capability": "document.pdf.crop@1", "settings": settings,
                "inputs": {"document": {"path": SAMPLE_PDF, "format": "pdf"}}, "output_dir": self.tmp,
            }})[0]
            self.assertIn(expected, response["error"]["message"])

    def test_extract_annotations_as_json_and_filter_pages(self):
        source = os.path.join(self.tmp, "annotated.pdf")
        with pikepdf.new() as pdf:
            pdf.add_blank_page()
            pdf.add_blank_page()
            annot = pdf.make_indirect(pikepdf.Dictionary(
                Type=pikepdf.Name.Annot, Subtype=pikepdf.Name.Highlight, Rect=[10, 20, 30, 40],
                Contents=pikepdf.String("Review this"), T=pikepdf.String("A reviewer"),
                A=pikepdf.Dictionary(S=pikepdf.Name.URI, URI=pikepdf.String("https://example.test"))))
            link = pikepdf.Dictionary(Subtype=pikepdf.Name.Link, Rect=[0, 0, 30, 30],
                                      A=pikepdf.Dictionary(S=pikepdf.Name.GoTo, D=[pdf.pages[0].obj, pikepdf.Name.Fit]))
            named = pikepdf.Dictionary(Subtype=pikepdf.Name.Link, Dest=pikepdf.String("Summary"))
            pdf.pages[1].obj.Annots = [annot, link, named]
            pdf.pages[0].obj.Annots = [annot]
            pdf.save(source)
        response = self.call({"method": "invoke", "params": {
            "capability": "document.extract.annotations@1", "settings": {"pages": "2"},
            "inputs": {"document": {"path": source, "format": "pdf"}}, "output_dir": self.tmp,
        }})[0]["result"]["outputs"]["annotations"]
        with open(response["path"], encoding="utf-8") as f:
            data = json.load(f)
        self.assertEqual(data["annotation_count"], 3)
        self.assertEqual(data["annotations"][1]["destination"], {"page": 1})
        self.assertEqual(data["annotations"][2]["destination"], {"name": "Summary"})
        self.assertEqual(data["annotations"][0], {"page": 2, "type": "Highlight", "rect": [10, 20, 30, 40],
                                                   "contents": "Review this", "title": "A reviewer",
                                                   "uri": "https://example.test"})

    def decrypt(self, path, password):
        return self.call({"method": "invoke", "params": {
            "capability": "document.pdf.decrypt@1", "settings": {"password": password},
            "inputs": {"document": {"path": path, "format": "pdf"}}, "output_dir": tempfile.mkdtemp(dir=self.tmp),
        }})[0]

    def test_decrypt_opens_every_kind_of_lock(self):
        with pikepdf.open(SAMPLE_PDF) as pdf:
            text = pdf.pages[0].Contents.read_bytes()
            for level in (2, 3, 4, 6):
                locked = os.path.join(self.tmp, f"locked{level}.pdf")
                pdf.save(locked, encryption=pikepdf.Encryption(user="us\u00e9r", owner="owner", R=level, aes=level >= 4,
                                                               metadata=level >= 4))
                # the same lock written straight into the trailer, as MuPDF does
                with open(locked, "rb") as f:
                    data = f.read()
                ref = re.search(rb"/Encrypt (\d+) 0 R", data)
                lock = re.search(rb"\n" + ref[1] + rb" 0 obj\s*(<<.*?>>)\s*endobj", data, re.S)[1]
                inline = os.path.join(self.tmp, f"inline{level}.pdf")
                with open(inline, "wb") as f:
                    f.write(data[:ref.start()] + b"/Encrypt " + lock + data[ref.end():])
                for path in (locked, inline):
                    for password in ("us\u00e9r", "owner"):
                        out = self.decrypt(path, password)["result"]["outputs"]["document"]
                        self.assertTrue(out["props"]["was_encrypted"])
                        self.assertEqual(out["props"]["pages"], 2)
                        with pikepdf.open(out["path"]) as opened:
                            self.assertFalse(opened.is_encrypted)
                            self.assertEqual(opened.pages[0].Contents.read_bytes(), text)
                    self.assertIn("password", self.decrypt(path, "wrong")["error"]["message"])
        plain = self.decrypt(SAMPLE_PDF, "secret")["result"]["outputs"]["document"]
        self.assertFalse(plain["props"]["was_encrypted"])

    def form(self, value, flags=0, encoding=None, **extra):
        path = os.path.join(self.tmp, "fields.pdf")
        with pikepdf.new() as pdf:
            pdf.add_blank_page()
            font = pikepdf.Dictionary(Type=pikepdf.Name.Font, Subtype=pikepdf.Name.Type1, BaseFont=pikepdf.Name.Helvetica)
            widget = pdf.make_indirect(pikepdf.Dictionary(
                Type=pikepdf.Name.Annot, Subtype=pikepdf.Name.Widget, FT=pikepdf.Name.Tx, F=4, Ff=flags,
                T=pikepdf.String("name"), V=pikepdf.String(value), Rect=[50, 600, 250, 700],
                DA=pikepdf.String("/Helv 12 Tf 0 g"), **extra))
            if encoding:    # how a reader with the right font drew it before
                look = pdf.make_stream(b"/Tx BMC q BT /Own 12 Tf (" + encoding + b") Tj ET Q EMC")
                look.Type, look.Subtype, look.BBox = pikepdf.Name.XObject, pikepdf.Name.Form, [0, 0, 200, 100]
                look.Resources = pikepdf.Dictionary(Font=pikepdf.Dictionary(Own=font, Helv=font))
                widget.AP = pikepdf.Dictionary(N=look)
            pdf.pages[0].obj.Annots = [widget]
            pdf.Root.AcroForm = pikepdf.Dictionary(Fields=[widget], NeedAppearances=True, DR=pikepdf.Dictionary(
                Font=pikepdf.Dictionary(Helv=pdf.make_indirect(font))))
            pdf.save(path)
        return path

    def flatten(self, path):
        return self.call({"method": "invoke", "params": {
            "capability": "document.pdf.flatten@1", "settings": {},
            "inputs": {"document": {"path": path, "format": "pdf"}}, "output_dir": tempfile.mkdtemp(dir=self.tmp),
        }})[0]

    def lines(self, path):
        response = self.flatten(path)
        self.assertIn("result", response, response)
        with pikepdf.open(response["result"]["outputs"]["document"]["path"]) as pdf:
            return [b"".join(bytes(s) for s in (ops[0] if str(op) == "TJ" else ops) if isinstance(s, pikepdf.String))
                    for form in pdf.pages[0].obj.Resources.XObject.values()
                    for ops, op in pikepdf.parse_content_stream(form) if str(op) in ("Tj", "TJ")]

    def test_flatten_draws_each_kind_of_text_field(self):
        long = "This sentence is much too long for a single line of the box"
        wrapped = self.lines(self.form(long, 1 << 12))
        self.assertGreater(len(wrapped), 1)
        self.assertEqual(b" ".join(wrapped).decode(), long)
        self.assertEqual(self.lines(self.form("one\ntwo", 1 << 12)), [b"one", b"two"])
        self.assertEqual(self.lines(self.form("AB12", 1 << 24, MaxLen=4)), [b"AB12"])
        self.assertEqual(self.lines(self.form("hidden", 1 << 13)), [b"******"])
        self.assertEqual(self.lines(self.form("Zo\u00eb? \u20ac5")), ["Zo\u00eb? \u20ac5".encode("cp1252")])

    def test_flatten_never_replaces_letters_with_question_marks(self):
        for flags in (0, 1 << 12):
            message = self.flatten(self.form("\u0141\u00f3d\u017a\nPL", flags)).get("error", {}).get("message", "")
            self.assertIn("cannot draw every letter in the field 'name'", message)
        self.assertEqual(self.lines(self.form("\u0141\u00f3d\u017a", encoding=b"\1\2\3\4")), [b"\1\2\3\4"])

    def test_locked_pdf_says_what_to_do(self):
        locked = os.path.join(self.tmp, "locked.pdf")
        with pikepdf.open(SAMPLE_PDF) as pdf:
            pdf.save(locked, encryption=pikepdf.Encryption(user="u", owner="o"))
        self.assertIn("document.pdf.decrypt", self.flatten(locked)["error"]["message"])

    def test_flatten_keeps_values_without_appearance(self):
        source = os.path.join(self.tmp, "form.pdf")
        with pikepdf.new() as pdf:
            pdf.add_blank_page()
            font = pdf.make_indirect(pikepdf.Dictionary(
                Type=pikepdf.Name.Font, Subtype=pikepdf.Name.Type1, BaseFont=pikepdf.Name.Helvetica))
            widget = pdf.make_indirect(pikepdf.Dictionary(
                Type=pikepdf.Name.Annot, Subtype=pikepdf.Name.Widget, FT=pikepdf.Name.Tx, F=4,
                T=pikepdf.String("name"), V=pikepdf.String("Jane Doe"), Rect=[50, 700, 300, 720],
                DA=pikepdf.String("/Helv 12 Tf 0 g")))
            pdf.pages[0].obj.Annots = [widget]
            pdf.Root.AcroForm = pikepdf.Dictionary(
                Fields=[widget], NeedAppearances=True,
                DR=pikepdf.Dictionary(Font=pikepdf.Dictionary(Helv=font)))
            pdf.save(source)

        flt = self.call({"method": "invoke", "params": {
            "capability": "document.pdf.flatten@1", "settings": {},
            "inputs": {"document": {"path": source, "format": "pdf"}}, "output_dir": self.tmp,
        }})[0]["result"]["outputs"]["document"]
        with pikepdf.open(flt["path"]) as pdf:
            drawn = b"".join(x.read_bytes() for x in pdf.pages[0].obj.Resources.XObject.values())
        self.assertIn(b"Jane Doe", drawn)


    def test_the_same_pdf_gives_the_same_file(self):
        for cap, settings in (("document.pdf.repair@1", {"linearize": True}),
                              ("document.pdf.repair@1", {"linearize": False}), ("document.pdf.flatten@1", {})):
            with self.subTest(cap=cap, settings=settings):
                files = []
                for run in range(2):
                    time.sleep(run * 1.1)  # qpdf made the file ID from the clock, which changes every second
                    reply = self.call({"method": "invoke", "params": {
                        "capability": cap, "settings": settings,
                        "inputs": {"document": {"path": SAMPLE_PDF, "format": "pdf"}},
                        "output_dir": tempfile.mkdtemp(dir=self.tmp)}})[0]
                    with open(reply["result"]["outputs"]["document"]["path"], "rb") as f:
                        files.append(f.read())
                self.assertEqual(files[0], files[1])


class AttachTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def saved(self, name, data=b"month,sales\n1,20\n"):
        path = os.path.join(self.tmp, name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            f.write(data)
        return path

    def attach(self, file, *more, document=SAMPLE_PDF, **settings):
        request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": "document.pdf.attach@1", "settings": {"extra_files": ",".join(more), **settings},
            "output_dir": tempfile.mkdtemp(dir=self.tmp),
            "inputs": {"document": {"path": document}, "file": {"path": file}}}}
        reply = json.loads(subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=json.dumps(request) + "\n",
                                          capture_output=True, text=True, encoding="utf-8").stdout)
        return reply["result"]["outputs"]["document"] if "result" in reply else reply["error"]["message"]

    def test_files_come_back_byte_for_byte_with_name_type_and_note(self):
        table, picture = self.saved("Umsätze 2026.csv"), self.saved("logo.png", bytes(range(256)))
        made = self.attach(table, picture, description="Behind chart 2", role="data")
        self.assertEqual((made["props"]["attached"], made["props"]["pages"]), (["Umsätze 2026.csv", "logo.png"], 2))
        with pikepdf.open(made["path"]) as pdf:
            self.assertEqual(set(pdf.attachments), {"Umsätze 2026.csv", "logo.png"})
            spec = pdf.attachments["Umsätze 2026.csv"]
            self.assertEqual((spec.get_file().read_bytes(), spec.get_file().mime_type, spec.description),
                             (b"month,sales\n1,20\n", "text/csv", "Behind chart 2"))
            self.assertEqual(pdf.attachments["logo.png"].get_file().read_bytes(), bytes(range(256)))
            self.assertEqual([(str(item.UF), str(item.AFRelationship)) for item in pdf.Root.AF],
                             [("Umsätze 2026.csv", "/Data"), ("logo.png", "/Data")])
            self.assertGreaterEqual(pdf.pdf_version, "1.7")

    def test_two_files_with_one_name_are_both_kept_and_copies_are_not_repeated(self):
        first, second = self.saved("jan/report.csv", b"1"), self.saved("feb/Report.csv", b"2")
        made = self.attach(first, second)
        self.assertEqual(made["props"]["attached"], ["report.csv", "Report (2).csv"])
        again = self.attach(first, self.saved("notes.md", b"# Notes"), document=made["path"])
        self.assertEqual((again["props"]["attached"], again["props"]["already_attached"], again["props"]["attachments"]),
                         (["notes.md"], ["report.csv"], 3))

    def test_the_panel_opens_only_on_request_and_runs_repeat(self):
        table = self.saved("table.csv")
        with pikepdf.open(self.attach(table)["path"]) as pdf:
            self.assertNotIn("/PageMode", pdf.Root)
        files = []
        for _ in range(2):
            made = self.attach(table, open_panel=True)
            with open(made["path"], "rb") as f:
                files.append(f.read())
        self.assertEqual(*files)
        with pikepdf.open(made["path"]) as pdf:
            self.assertEqual(str(pdf.Root.PageMode), "/UseAttachments")

    def test_a_missing_file_stops_the_run(self):
        self.assertIn("gone.csv", self.attach(self.saved("table.csv"), os.path.join(self.tmp, "gone.csv")))


if __name__ == "__main__":
    unittest.main()
