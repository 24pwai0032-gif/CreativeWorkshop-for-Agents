"""librosa provider: speaks provider-protocol@1 for musical beat, tempo, and pitch analysis."""
import json
import os
import subprocess
import sys
import tempfile

os.environ.setdefault("NUMBA_CACHE_DIR", os.path.join(sys.prefix, "numba-cache"))

import imageio_ffmpeg
import librosa
import numpy as np
import soundfile

PROVIDER = "librosa"


class Stop(Exception):
    """The recording is fine but the settings cannot work with it."""

    def __init__(self, message, fix):
        super().__init__(message)
        self.fix = fix


def _listen(sound):
    """One channel to listen to. Left and right can be mirror images of each other, and mixing those leaves
    next to nothing, so the louder one is used then."""
    y, sr = sound
    if y.ndim == 1 or not y.size:
        return y.reshape(-1), sr
    mix = y.mean(axis=0)
    levels = np.sqrt(np.mean(y ** 2, axis=1))
    if np.sqrt(np.mean(mix ** 2)) < 0.25 * levels.max():
        return y[int(levels.argmax())], sr
    return mix, sr


def _load(inp, out_dir):
    """The sound as mono at its own rate. Formats libsndfile can't open, such as M4A, AAC and WMA, go through ffmpeg first."""
    try:
        return _listen(librosa.load(inp, sr=None, mono=False))
    except soundfile.LibsndfileError:
        pass
    with tempfile.TemporaryDirectory(dir=out_dir) as work:
        wav = os.path.join(work, "sound.wav")
        proc = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-nostdin", "-i", inp,
                               "-map", "0:a:0", "-c:a", "pcm_f32le", wav],
                              capture_output=True, text=True, encoding="utf-8", errors="replace")
        if proc.returncode or not os.path.isfile(wav):
            raise ValueError(f"no sound could be read from this file: {proc.stderr.strip()[-300:]}")
        return _listen(librosa.load(wav, sr=None, mono=False))


def analyze_beats(inp, s, out_dir):
    y, sr = _load(inp, out_dir)
    tempo, beats = librosa.beat.beat_track(y=y, sr=sr, units="time")
    onsets = librosa.onset.onset_detect(y=y, sr=sr, units="time")
    bpm = float(np.asarray(tempo).reshape(-1)[0]) if np.asarray(tempo).size else 0.0
    report = {
        "tempo_bpm": round(bpm, 2),
        "beats_sec": [round(float(t), 4) for t in beats],
        "onsets_sec": [round(float(t), 4) for t in onsets],
        "beat_count": int(len(beats)),
        "onset_count": int(len(onsets)),
    }
    out = os.path.join(out_dir, "beats.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return {"beats": {"path": out, "format": "json",
                      "props": {"tempo_bpm": report["tempo_bpm"], "beat_count": report["beat_count"]}}}


def analyze_tempo(inp, s, out_dir):
    y, sr = _load(inp, out_dir)
    onset_envelope = librosa.onset.onset_strength(y=y, sr=sr)
    # With no onsets librosa still returns its prior (about 120 BPM), so report 0 like beat tracking does.
    bpm = 0.0
    if onset_envelope.any():
        bpm = float(librosa.feature.tempo(onset_envelope=onset_envelope, sr=sr)[0])
    report = {"bpm": round(bpm, 2), "duration_sec": round(float(len(y) / sr), 3), "sample_rate": int(sr)}
    out = os.path.join(out_dir, "tempo.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return {"tempo": {"path": out, "format": "json", "props": {"bpm": report["bpm"]}}}


def analyze_pitch(inp, s, out_dir):
    fmin = float(s.get("min_hz", 65))
    fmax = float(s.get("max_hz", 2093))
    y, sr = _load(inp, out_dir)
    fmax = min(fmax, sr / 2)        # a recording holds nothing above half its sample rate
    if fmax < fmin * 1.06:
        raise Stop(f"the pitch range from {fmin:g} to {fmax:g} Hz is empty or narrower than a semitone",
                   f"choose a max_hz clearly above min_hz, and both below {sr / 2:g} Hz for this recording")
    # pyin needs one period of fmin to fit in a frame; 2048 is too short at 192 kHz.
    frame_length = max(2048, 2 ** int(np.ceil(np.log2(sr / fmin + 2))))
    # How many semitones a second the pitch may move. Between two frames it cannot cross more than the whole range.
    semitones = int(12 * np.log2(fmax / fmin))
    speed = min(35.92, semitones * sr / (12 * (frame_length // 4)))
    f0, voiced_flag, _ = librosa.pyin(y, fmin=fmin, fmax=fmax, sr=sr, frame_length=frame_length,
                                      max_transition_rate=speed)
    times = librosa.times_like(f0, sr=sr, hop_length=frame_length // 4)
    voiced = [float(v) for v in f0 if np.isfinite(v)]
    median_hz = round(float(np.median(voiced)), 2) if voiced else None
    frames = [
        {"time_sec": round(float(t), 4),
         "f0_hz": round(float(v), 2) if np.isfinite(v) else None,
         "voiced": bool(vf)}
        for t, v, vf in zip(times, f0, voiced_flag)
    ]
    report = {
        "median_hz": median_hz,
        "voiced_frames": len(voiced),
        "total_frames": len(frames),
        "frames": frames,
    }
    out = os.path.join(out_dir, "pitch.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return {"pitch": {"path": out, "format": "json",
                      "props": {"median_hz": median_hz, "voiced_frames": len(voiced)}}}


HANDLERS = {
    "audio.analyze.beats": analyze_beats,
    "audio.analyze.tempo": analyze_tempo,
    "audio.analyze.pitch": analyze_pitch,
}


def invoke(params):
    cap = params["capability"].split("@")[0]
    if cap not in HANDLERS:
        raise LookupError(cap)
    return {"outputs": HANDLERS[cap](params["inputs"]["audio"]["path"],
                                     params.get("settings") or {}, params["output_dir"])}


def describe(_params):
    return {"provider": PROVIDER, "upstream_version": librosa.__version__,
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
                resp = _error(rid, "protocol.unknown-method", f"unknown method {req.get('method')!r}", "use describe or invoke")
            else:
                resp = {"jsonrpc": "2.0", "id": rid, "result": method(req.get("params") or {})}
        except LookupError as exc:
            resp = _error(rid, "provider.unsupported", f"librosa does not implement {exc}", "check machine.yaml bindings")
        except Stop as exc:
            resp = _error(rid, "settings.invalid", str(exc), exc.fix)
        except Exception as exc:
            resp = _error(rid, "provider.failed", f"{type(exc).__name__}: {exc}", "check that the input is a valid audio file")
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
