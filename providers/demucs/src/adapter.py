"""demucs provider: speaks provider-protocol@1 to split songs into stems with Demucs v4 (htdemucs) on the CPU."""
import io
import json
import math
import os
import sys
import wave
import zipfile
from pathlib import Path

import demucs
import sphn
import torch
from demucs.api import Separator
from demucs.audio import convert_audio

MODEL, CHECKSUM = "955717e8", "8726e21a"   # htdemucs, Demucs v4's default: one hybrid transformer, four stems
STEMS = ("vocals", "drums", "bass", "other")
MAX_MINUTES = 10                            # memory grows with length: 1.5 GB for 3 minutes, 3.3 GB for 10
STAMP = (2020, 1, 1, 0, 0, 0)               # a fixed date inside the ZIP, so the same song gives the same bytes
_SEPARATOR = None


class Refusal(ValueError):
    def __init__(self, message, fix):
        super().__init__(message)
        self.fix = fix


def _separator():
    global _SEPARATOR
    if _SEPARATOR is None:
        folder = os.path.join(os.environ.get("CW_FILES_DIR") or os.path.join(sys.prefix, "files"), "model")
        if not os.path.isfile(os.path.join(folder, f"{MODEL}-{CHECKSUM}.th")):
            raise RuntimeError(f"the htdemucs model is missing from {folder}; rebuild the tool with: cw add demucs")
        # shifts=0: Demucs' random time shift is left out, so a song gives the same stems on every run
        _SEPARATOR = Separator(model=MODEL, repo=Path(folder), device="cpu", shifts=0, overlap=0.25, split=True)
    return _SEPARATOR


def _read(path):
    """Returns the audio as channels x samples floats, its sample rate and its channel count."""
    name = os.path.basename(path)
    unreadable = Refusal(f"{name} could not be read as audio",
                         "convert it to WAV, FLAC, MP3 or Ogg first with audio.format.convert")
    try:
        seconds = sphn.durations([path])[0]
    except Exception:
        raise unreadable from None
    if seconds is None:
        raise unreadable
    if seconds > MAX_MINUTES * 60:
        raise Refusal(f"{name} is {seconds / 60:.1f} minutes long, and this utility separates up to {MAX_MINUTES} minutes",
                      f"split it into parts of up to {MAX_MINUTES} minutes with audio.edit.split, then separate each part")
    try:
        data, rate = sphn.read(path)
    except Exception:
        raise unreadable from None
    channels, samples = data.shape
    if not samples:
        raise Refusal(f"{name} holds no sound", "check that the right file was given")
    if channels > 2:
        raise Refusal(f"{name} has {channels} channels, and the model separates mono or stereo",
                      "mix it down to stereo first with audio.format.channels")
    return torch.from_numpy(data), int(rate), channels


def _separate(path):
    """Returns each stem at the input's sample rate, channel count and length, and those three."""
    wav, rate, channels = _read(path)
    separator = _separator()
    # always convert, even at 44.1 kHz: Demucs only converts a mono input when it also resamples it
    music = convert_audio(wav, rate, separator.samplerate, separator.audio_channels)
    with torch.inference_mode():
        _, stems = separator.separate_tensor(music)
    return stems, rate, channels, wav.shape[1]


def _back(stem, rate, channels, samples):
    stem = convert_audio(stem, _separator().samplerate, rate, channels)[:, :samples]
    return torch.nn.functional.pad(stem, (0, samples - stem.shape[1]))


def _wav(stem, rate):
    """16-bit WAV bytes and the peak level in dBFS (None for silence)."""
    pcm = (stem * 2 ** 15).round().clamp(-2 ** 15, 2 ** 15 - 1).to(torch.int16)
    peak = int(pcm.abs().max()) if pcm.numel() else 0
    out = io.BytesIO()
    with wave.open(out, "wb") as file:
        file.setnchannels(pcm.shape[0])
        file.setsampwidth(2)
        file.setframerate(rate)
        file.writeframes(pcm.T.contiguous().numpy().astype("<i2").tobytes())
    return out.getvalue(), (round(20 * math.log10(peak / 2 ** 15), 1) if peak else None)


def stems(params):
    found, rate, channels, samples = _separate(params["inputs"]["audio"]["path"])
    out = os.path.join(params["output_dir"], "stems.zip")
    listed = []
    with zipfile.ZipFile(out, "w") as archive:     # WAV barely compresses, so the stems are stored as they are
        for name in STEMS:
            data, peak = _wav(_back(found[name], rate, channels, samples), rate)
            archive.writestr(zipfile.ZipInfo(f"{name}.wav", date_time=STAMP), data)
            listed.append({"name": name, "file": f"{name}.wav", "peak_dbfs": peak})
        manifest = {"model": "htdemucs", "sample_rate": rate, "channels": channels,
                    "seconds": round(samples / rate, 3), "stems": listed}
        archive.writestr(zipfile.ZipInfo("manifest.json", date_time=STAMP), json.dumps(manifest, indent=2) + "\n")
    return {"outputs": {"archive": {"path": out, "format": "zip",
                                    "props": {"stems": len(listed), "seconds": manifest["seconds"],
                                              "sample_rate": rate, "channels": channels}}}}


def vocals(params):
    keep = (params.get("settings") or {}).get("keep", "vocals")
    if keep not in ("vocals", "instrumental"):
        raise Refusal(f"keep must be vocals or instrumental, not {keep!r}",
                      "use keep=vocals for the voice alone or keep=instrumental for the music without it")
    found, rate, channels, samples = _separate(params["inputs"]["audio"]["path"])
    part = found["vocals"] if keep == "vocals" else found["drums"] + found["bass"] + found["other"]
    data, peak = _wav(_back(part, rate, channels, samples), rate)
    out = os.path.join(params["output_dir"], f"{keep}.wav")
    with open(out, "wb") as file:
        file.write(data)
    return {"outputs": {"audio": {"path": out, "format": "wav",
                                  "props": {"keep": keep, "seconds": round(samples / rate, 3), "sample_rate": rate,
                                            "channels": channels, "peak_dbfs": peak}}}}


HANDLERS = {"audio.separate.stems@1": stems, "audio.separate.vocals@1": vocals}


def describe(_params):
    return {"provider": "demucs", "upstream_version": demucs.__version__, "bindings": sorted(HANDLERS)}


def invoke(params):
    handler = HANDLERS.get(params.get("capability"))
    if handler is None:
        raise LookupError(params.get("capability"))
    return handler(params)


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
                resp = _error(rid, "protocol.unknown-method", f"unknown method {req.get('method')!r}", "use describe or invoke")
            else:
                resp = {"jsonrpc": "2.0", "id": rid, "result": method(req.get("params") or {})}
        except Refusal as exc:
            resp = _error(rid, "input.unsupported", str(exc), exc.fix)
        except LookupError as exc:
            resp = _error(rid, "provider.unsupported", f"demucs does not implement {exc}", "check machine.yaml bindings")
        except Exception as exc:
            resp = _error(rid, "provider.failed", f"{type(exc).__name__}: {exc}", "check that the input is a valid audio file")
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
