import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest


ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def path(self, name, data=None):
        path = os.path.join(self.tmp, name)
        if data is not None:
            with open(path, "w", encoding="utf-8") as f:
                f.write(data)
        return path

    def invoke(self, cap, inputs, settings=None):
        request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": cap + "@1", "settings": settings or {}, "output_dir": tempfile.mkdtemp(dir=self.tmp),
            "inputs": {name: {"path": path} for name, path in inputs.items()}}}
        out = subprocess.run([sys.executable, "-I", ADAPTER], input=json.dumps(request) + "\n",
                             capture_output=True, text=True, env=os.environ).stdout
        return json.loads(out.splitlines()[-1])


class GltfpackTests(Base):
    def grid(self, size=60):
        lines = [f"v {x} {y} {(x * y) % 3}" for y in range(size) for x in range(size)]
        for y in range(size - 1):
            for x in range(size - 1):
                a = y * size + x + 1
                lines += [f"f {a} {a + 1} {a + size}", f"f {a + 1} {a + size + 1} {a + size}"]
        return self.path("grid.obj", "\n".join(lines) + "\n")

    def size(self, cap, source, settings=None):
        response = self.invoke(cap, {"mesh": source}, settings)
        out = response["result"]["outputs"]["mesh"]["path"]
        with open(out, "rb") as f:
            self.assertEqual(f.read(4), b"glTF")
        return os.path.getsize(out)

    def test_compression_is_smaller_than_optimizing(self):
        source = self.grid()
        plain = self.size("3d.format.optimize", source)
        self.assertLess(self.size("3d.format.compress", source), plain)
        self.assertLess(self.size("3d.format.compress", source, {"level": "high"}), plain)

    def test_other_formats_get_a_hint(self):
        response = self.invoke("3d.format.compress", {"mesh": self.path("a.ply", "ply")})
        self.assertIn("3d.format.convert", response["error"]["message"])

    def test_broken_model_errors(self):
        response = self.invoke("3d.format.optimize", {"mesh": self.path("bad.glb", "not a model")})
        self.assertIn("error", response)


if __name__ == "__main__":
    unittest.main()
