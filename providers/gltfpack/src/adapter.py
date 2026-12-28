"""gltfpack provider: optimise and compress 3D models with the prebuilt gltfpack binary."""
import json
import os
import sys
import shutil
import struct
import subprocess

PROVIDER = "gltfpack"


def _binary():
    name = "gltfpack.exe" if os.name == "nt" else "gltfpack"
    bin_dir = os.environ.get("CW_BIN_DIR") or os.path.join(sys.prefix, "bin")
    found = os.path.join(bin_dir, name)
    return found if os.path.isfile(found) else shutil.which(name) or found


def _run(inputs, out_dir, extra):
    source = inputs["mesh"]["path"]
    if not source.lower().endswith((".glb", ".gltf", ".obj")):
        raise ValueError("gltfpack reads GLB, glTF or OBJ: convert with 3d.format.convert first")
    out = os.path.join(out_dir, "mesh.glb")
    # -kn and -km keep node and material names, which game and web code look up
    done = subprocess.run([_binary(), "-i", source, "-o", out, "-kn", "-km", *extra],
                          capture_output=True, text=True, timeout=600)
    if done.returncode or not os.path.isfile(out):
        raise ValueError((done.stderr or done.stdout).strip() or "gltfpack failed")
    with open(out, "rb") as f:
        magic = struct.unpack("<4s", f.read(4))[0]
    if magic != b"glTF":
        raise ValueError("gltfpack did not write a GLB file")
    return {"mesh": {"path": out, "format": "glb",
                     "props": {"bytes": os.path.getsize(out), "source_bytes": os.path.getsize(source)}}}


def optimize(inputs, s, out_dir):
    return _run(inputs, out_dir, ["-noq"])


def compress(inputs, s, out_dir):
    return _run(inputs, out_dir, ["-cc" if s.get("level") == "high" else "-c"])


HANDLERS = {
    "3d.format.optimize": optimize,
    "3d.format.compress": compress,
}


def invoke(params):
    cap = params["capability"].split("@")[0]
    if cap not in HANDLERS:
        raise LookupError(cap)
    return {"outputs": HANDLERS[cap](params["inputs"], params.get("settings") or {}, params["output_dir"])}


def describe(_params):
    return {"provider": PROVIDER, "upstream_version": "1.3",
            "bindings": [f"{k}@1" for k in HANDLERS]}


METHODS = {"describe": describe, "invoke": invoke}


def _error(request_id, code, message, fix):
    return {"jsonrpc": "2.0", "id": request_id,
            "error": {"code": -32000, "message": message,
                      "data": {"code": code, "message": message, "fix": fix}}}


def main():
    for line in sys.stdin:
        if not line.strip():
            continue
        req = json.loads(line)
        rid = req.get("id")
        method = METHODS.get(req.get("method"))
        try:
            if method is None:
                resp = _error(rid, "protocol.unknown-method", "unknown method", "use describe or invoke")
            else:
                resp = {"jsonrpc": "2.0", "id": rid, "result": method(req.get("params") or {})}
        except LookupError as exc:
            resp = _error(rid, "provider.unsupported", f"gltfpack does not implement {exc}", "check machine.yaml bindings")
        except Exception as exc:
            resp = _error(rid, "provider.failed", f"{type(exc).__name__}: {exc}", "check that the input is a valid 3D model")
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
