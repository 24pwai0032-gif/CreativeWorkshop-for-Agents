"""Provider tests for Pandoc adapter."""
import base64
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")
SAMPLE_MD = os.path.join(ROOT, "conformance", "fixtures", "document", "sample.md")


class PandocTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def call(self, *requests):
        bin_dir = os.path.join(os.path.dirname(os.path.dirname(sys.executable)), "bin")
        env = {**os.environ, "CW_BIN_DIR": bin_dir}
        lines = "".join(json.dumps({"jsonrpc": "2.0", "id": i, **r}) + "\n" for i, r in enumerate(requests))
        out = subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=lines, capture_output=True, text=True,
                             encoding="utf-8", env=env).stdout
        return [json.loads(line) for line in out.splitlines()]

    def test_markdown_to_html_and_docx(self):
        html = self.call({"method": "invoke", "params": {
            "capability": "document.convert.markup@1", "settings": {"format": "html", "standalone": True},
            "inputs": {"document": {"path": SAMPLE_MD, "format": "md"}}, "output_dir": self.tmp,
        }})[0]["result"]["outputs"]["document"]
        with open(html["path"], encoding="utf-8") as f:
            self.assertIn("CreativeWorkshop Sample", f.read())

        docx = self.call({"method": "invoke", "params": {
            "capability": "document.convert.markup@1", "settings": {"format": "docx", "standalone": True},
            "inputs": {"document": {"path": SAMPLE_MD, "format": "md"}}, "output_dir": self.tmp,
        }})[0]["result"]["outputs"]["document"]
        self.assertGreater(os.path.getsize(docx["path"]), 1000)

    def test_html_uses_the_title_of_the_document(self):
        for front, title in (("---\ntitle: Annual report\n---\n\n", "Annual report"), ("", "Document")):
            source = os.path.join(self.tmp, "report.md")
            with open(source, "w", encoding="utf-8") as f:
                f.write(front + "Hello\n")
            html = self.call({"method": "invoke", "params": {
                "capability": "document.convert.markup@1", "settings": {"format": "html"},
                "inputs": {"document": {"path": source, "format": "md"}}, "output_dir": self.tmp,
            }})[0]["result"]["outputs"]["document"]
            with open(html["path"], encoding="utf-8") as f:
                self.assertIn(f"<title>{title}</title>", f.read())

    def test_docx_pictures_are_embedded_in_html(self):
        svg = b'<svg xmlns="http://www.w3.org/2000/svg" width="8" height="8"><rect width="8" height="8"/></svg>'
        picture = "data:image/svg+xml;base64," + base64.b64encode(svg).decode()
        source = os.path.join(self.tmp, "picture.md")
        with open(source, "w", encoding="utf-8") as f:
            f.write(f"![dot]({picture})\n")

        def convert(path, fmt):
            return self.call({"method": "invoke", "params": {
                "capability": "document.convert.markup@1", "settings": {"format": fmt, "standalone": True},
                "inputs": {"document": {"path": path, "format": "md"}}, "output_dir": self.tmp,
            }})[0]["result"]["outputs"]["document"]["path"]

        with open(convert(convert(source, "docx"), "html"), encoding="utf-8") as f:
            self.assertIn('src="data:image/', f.read())

    def markdown(self, text, fmt, back="html"):
        """The text converted to a format, and that result converted back so that it can be read."""
        source = os.path.join(self.tmp, "source.md")
        with open(source, "w", encoding="utf-8") as f:
            f.write(text)
        for target in filter(None, (fmt, back)):
            answer = self.call({"method": "invoke", "params": {
                "capability": "document.convert.markup@1", "settings": {"format": target, "standalone": False},
                "inputs": {"document": {"path": source, "format": "md"}}, "output_dir": self.tmp}})[0]
            self.assertIn("result", answer, answer)
            source = answer["result"]["outputs"]["document"]["path"]
        with open(source, encoding="utf-8") as f:
            return " ".join(f.read().split())

    def test_html_tags_in_markdown_keep_their_meaning(self):
        dot = ("data:image/png;base64,"
               "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==")
        text = (f'H<sub>2</sub>O <b>bold *both*</b> one<br>two <a href="https://e.com">site</a>\n\n'
                f'<p align="center"><img src="{dot}" alt="a > b" width="50"></p>\n\n'
                '<h2 align="center">Head *line*</h2>\n\n'
                '<table>\n<tr><th>A</th></tr>\n<tr><td>\n\n- **item**\n\n</td></tr>\n</table>\n\n'
                '<ul><li>one<ul><li>inner</li></ul></li></ul>\n\n<pre><code>x  y</code></pre>\n')
        for fmt in ("docx", "odt"):
            html = self.markdown(text, fmt)
            for part in ("<sub>2</sub>", "one<br /> two", 'href="https://e.com"', "data:image/png", "<table", "<li>"):
                self.assertIn(part, html, (fmt, part))
            self.assertRegex(html, r"<h2[^>]*>(<span[^>]*></span>)?Head <em>line</em></h2>")
            self.assertRegex(html, r"<strong>bold <em>both</em></strong>|<strong>bold </strong><em><strong>both")
            self.assertEqual(html.count("<ul>"), 3)
            self.assertNotIn("cwkept", html)

    def test_loose_or_unknown_tags_never_cost_text(self):
        text = ("a </b> b <b>c\n\n<table>\n\nd\n\n<!-- note -->\n\n5 < 6 > 3 cwkept1 <span>e</span> `<br>` f\n\n"
                "</ul>\n\ng <code>h_i <b>j</b></code> <b title='</b>'>k</b>\n")
        for fmt in ("docx", "odt", "rtf", "tex"):
            out = self.markdown(text, fmt, None if fmt == "tex" else "md")
            for word in "abcdefgk":
                self.assertRegex(out, rf"\b{word}\b", fmt)
            self.assertRegex(out.replace("\\", ""), r"h_i ?j", fmt)
            self.assertIn("cwkept1", out)

    def test_html_tags_stay_as_written_where_html_is_allowed(self):
        text = "H<sub>2</sub>O<br>x\n\n<div align=\"center\">\n\ny\n\n</div>\n"
        self.assertIn("H<sub>2</sub>O<br>x", self.markdown(text, "md", None))
        self.assertIn("H<sub>2</sub>O<br>x", self.markdown(text, "html", None))

    def test_code_keeps_what_is_more_than_text(self):
        text = "<code>[Foo](https://e.com)</code> <tt>f()[^1] $x^2$</tt> <code>a <b>b</b></code>\n\n[^1]: The note.\n"
        tex = self.markdown(text, "tex", None)
        for part in (r"\href{https://e.com}{\texttt{Foo}}", r"\footnote{The note.}", r"\(x^2\)", r"\texttt{a\ b}"):
            self.assertIn(part, tex)
        self.assertIn(r"<code>C:\Users\bob</code>", self.markdown("<code>C:\\Users\\bob</code>\n", "docx"))

    def test_headings_and_code_blocks_written_over_several_lines(self):
        html = self.markdown('<h1 align="center">\n\nMy *Project*\n\n</h1>\n\n<h3>\n<p>\nThird\n</p>\n</h3>\n\n<h2>\n\n- item\n\n</h2>\n\n'
                             "<pre>\nsrc/\n  main.py &amp; <b>b</b>\n</pre>\n", "docx")
        self.assertRegex(html, r"<h1[^>]*>My <em>Project</em></h1>")
        self.assertRegex(html, r"<h3[^>]*>Third</h3>")
        self.assertNotIn("<h2", html)
        self.assertIn("item", html)
        self.assertIn("<pre><code>src/ main.py &amp; b", html)

    def test_text_in_a_place_html_does_not_allow_is_kept(self):
        text = "<dl>\n<dt>A</dt>\n<dd>one</dd>\n\nbetween\n\n<dt>B</dt>\n<dd>two</dd>\n</dl>\n"
        out = self.markdown(text, "docx", "md")
        for word in ("A", "one", "between", "B", "two"):
            self.assertIn(word, out)

    def test_html_too_broken_to_read_is_left_as_it_was(self):
        out = self.markdown("<dl>\n\n<pre>\none\n<pre>\n\ntwo\n\n</pre>\n</pre>\nthree\n<pre>four</pre>\n\n</dl>\n", "docx", "md")
        self.assertIn("two", out)
        self.assertIn("three", out)

    def test_an_embedded_page_is_left_out_and_never_opened(self):
        page = os.path.join(self.tmp, "page.html").replace(os.sep, "/")
        with open(page, "w", encoding="utf-8") as f:
            f.write("<p>TOP-SECRET</p>")
        for src in (page, "file://" + page, "http://127.0.0.1:9/x"):
            frame = f'<iframe src="{src}"></iframe><pre><ifr<iframe>ame src="{src}"></ifr<iframe>ame></pre>'
            out = self.markdown(f"<table><tr><td>{frame} kept</td></tr></table>\n\n<b>{frame}</b>\n\n{frame}\n", "docx")
            self.assertIn("kept", out)
            self.assertNotIn("SECRET", out)

    def test_backslashes_are_text_unless_the_result_is_latex(self):
        text = "Open C:\\Users\\bob\\new and \\d+ now.\n\n\\Server first\n\n\\newpage\n\nLast\n"
        for fmt, back in (("html", None), ("docx", "html"), ("odt", "html"), ("epub", "html")):
            out = self.markdown(text, fmt, back)
            for part in (r"Open C:\Users\bob\new and \d+ now.", r"\Server first", "Last"):
                self.assertIn(part, out, fmt)
            self.assertNotIn("newpage", out)
        self.assertIn(r"\textbf{x} \newpage", self.markdown("\\textbf{x}\n\n\\newpage\n", "tex", None))

    def test_formulas_written_for_github(self):
        text = "so $`a^2`$ and $b^2$\n\n```math\nc^2\n```\n\n```python\nd\n```\n"
        tex = self.markdown(text, "tex", None)
        for part in (r"\(a^2\)", r"\(b^2\)", r"\[c^2\]"):
            self.assertIn(part, tex)
        # LaTeX stops at an empty line in a formula
        self.assertIn(r"\[a + b\]", self.markdown("```math\na\n\n+ b\n```\n", "tex", None))
        self.assertIn(r"\label{eq}", self.markdown("``` {.math #eq}\na\n```\n", "tex", None))
        # the Markdown this tool writes can be read again
        self.assertIn(r"\(a^2\)", self.markdown(self.markdown(text, "md", None), "tex", None))

    def test_a_document_cannot_read_other_files(self):
        private = os.path.join(self.tmp, "private.txt").replace(os.sep, "/")
        with open(private, "w", encoding="utf-8") as f:
            f.write("TOP-SECRET")
        photo = os.path.join(self.tmp, "private.svg").replace(os.sep, "/")
        with open(photo, "w", encoding="utf-8") as f:
            f.write('<svg xmlns="http://www.w3.org/2000/svg" width="8" height="8"><desc>TOP-SECRET</desc></svg>')
        for ext, fmt, text in (("rst", "html", f"Title\n\n.. include:: {private}\n"),
                               ("rst", "html", f"Title\n\n.. csv-table:: x\n   :file: {private}\n"),
                               ("tex", "html", f"Title \\input{{{private}}}\n"),
                               ("org", "html", f'Title\n\n#+INCLUDE: "{private}"\n'),
                               ("md", "epub", f"Title\n\n![x]({photo})\n")):
            source, out_dir = os.path.join(self.tmp, f"doc.{ext}"), tempfile.mkdtemp(dir=self.tmp)
            with open(source, "w", encoding="utf-8") as f:
                f.write(text)
            with self.subTest(format=ext, text=text):
                res = self.call({"method": "invoke", "params": {
                    "capability": "document.convert.markup@1", "settings": {"format": fmt},
                    "inputs": {"document": {"path": source, "format": ext}}, "output_dir": out_dir}})[0]
                self.assertIn("error", res)
                self.assertIn("embed", res["error"]["data"]["fix"].lower())
                self.assertNotIn("TOP-SECRET", str(res))
                self.assertNotIn(private, str(res))
                self.assertEqual(os.listdir(out_dir), [])

    def test_missing_image_never_replaces_previous_export(self):
        for ext, text in (("md", "Document\n\n![Flower](missing.png)\n"),
                          ("html", '<p>Document</p><img src="missing.png" alt="Flower">')):
            source = os.path.join(self.tmp, "in." + ext)
            with open(source, "w", encoding="utf-8") as f:
                f.write(text)
            for fmt in ("docx", "odt", "epub", "rtf"):
                with self.subTest(ext=ext, fmt=fmt):
                    out_dir = tempfile.mkdtemp(dir=self.tmp)
                    out_path = os.path.join(out_dir, "document." + fmt)
                    with open(out_path, "wb") as f:
                        f.write(b"previous export")
                    res = self.call({"method": "invoke", "params": {
                        "capability": "document.convert.markup@1", "settings": {"format": fmt},
                        "inputs": {"document": {"path": source, "format": ext}}, "output_dir": out_dir}})[0]
                    self.assertIn("error", res)
                    self.assertIn("embed", res["error"]["data"]["fix"].lower())
                    with open(out_path, "rb") as f:
                        self.assertEqual(f.read(32), b"previous export")
                    self.assertEqual(os.listdir(out_dir), [os.path.basename(out_path)])

    def test_standard_latex_packages_are_not_missing_content(self):
        # Pandoc reports unavailable .sty files at INFO, even for its own standalone output.
        source = os.path.join(self.tmp, "example.tex")
        with open(source, "w", encoding="utf-8") as f:
            f.write(r"\documentclass{article}\usepackage{xcolor}\begin{document}Sample text\end{document}")
        res = self.call({"method": "invoke", "params": {
            "capability": "document.convert.markup@1", "settings": {"format": "html"},
            "inputs": {"document": {"path": source, "format": "tex"}}, "output_dir": self.tmp}})[0]
        with open(res["result"]["outputs"]["document"]["path"], encoding="utf-8") as f:
            self.assertIn("Sample text", f.read())

    def test_link_only_html_keeps_the_reference(self):
        source = os.path.join(self.tmp, "linked.md")
        with open(source, "w", encoding="utf-8") as f:
            f.write("![Figure](figure.png)\n")
        res = self.call({"method": "invoke", "params": {
            "capability": "document.convert.markup@1", "settings": {"format": "html", "standalone": False},
            "inputs": {"document": {"path": source, "format": "md"}}, "output_dir": self.tmp}})[0]
        with open(res["result"]["outputs"]["document"]["path"], encoding="utf-8") as f:
            self.assertIn('src="figure.png"', f.read())


    def convert(self, path, fmt, **settings):
        return self.call({"method": "invoke", "params": {
            "capability": "document.convert.markup@1", "settings": {"format": fmt, **settings},
            "inputs": {"document": {"path": path}}, "output_dir": tempfile.mkdtemp(dir=self.tmp)}})[0]

    def text(self, path, fmt, **settings):
        response = self.convert(path, fmt, **settings)
        self.assertNotIn("error", response, response.get("error"))
        with open(response["result"]["outputs"]["document"]["path"], encoding="utf-8") as f:
            return f.read()

    def test_pictures_inside_a_document_reach_the_text(self):
        picture = ("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==")
        source = os.path.join(self.tmp, "source.md")
        with open(source, "w", encoding="utf-8") as f:
            f.write(f"Before ![dot](data:image/png;base64,{picture}) after\n")
        for kind in ("docx", "odt", "epub", "rtf"):
            packed = self.convert(source, kind)["result"]["outputs"]["document"]["path"]
            for fmt, settings in (("md", {}), ("rst", {}), ("html", {}), ("html", {"standalone": False})):
                with self.subTest(kind=kind, fmt=fmt, **settings):
                    text = self.text(packed, fmt, **settings)
                    self.assertIn("data:image/png;base64," + picture, text)
                    self.assertNotIn("cw-pictures", text)
            with self.subTest(kind=kind, fmt="tex"):
                error = self.convert(packed, "tex")["error"]
                self.assertIn("pictures", error["message"])
                self.assertIn("html", error["data"]["fix"])

    def test_a_document_without_pictures_still_becomes_latex(self):
        packed = self.convert(SAMPLE_MD, "docx")["result"]["outputs"]["document"]["path"]
        self.assertIn("CreativeWorkshop Sample", self.text(packed, "tex"))

    def test_literal_picture_paths_in_text_are_kept(self):
        source = os.path.join(self.tmp, "note.md")
        with open(source, "w", encoding="utf-8") as f:
            f.write("Look in cw-pictures/media/image1.png for a copy.")
        packed = self.convert(source, "docx")["result"]["outputs"]["document"]["path"]
        for fmt in ("tex", "md", "html", "rst"):
            with self.subTest(fmt=fmt):
                self.assertIn("cw-pictures/media/image1.png", self.text(packed, fmt))

    def test_accents_and_quotes_survive_older_text_files(self):
        text = "\u201ccaf\u00e9\u201d \u2013 \u20ac5"
        for encoding in ("utf-8", "utf-8-sig", "utf-16", "cp1252"):
            for name, body in (("note.md", text), ("page.html", f"<p>{text}</p>"), ("NOTE.TXT", text)):
                with self.subTest(encoding=encoding, name=name):
                    path = os.path.join(self.tmp, name)
                    with open(path, "w", encoding=encoding) as f:
                        f.write(body)
                    self.assertIn(text, self.text(path, "html"))


if __name__ == "__main__":
    unittest.main()
