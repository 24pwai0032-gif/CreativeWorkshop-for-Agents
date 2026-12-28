"""Provider tests for librosa adapter."""
import json
import math
import os
import random
import shutil
import subprocess
import sys
import tempfile
import unittest
import wave

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")
WAV = os.path.join(ROOT, "conformance", "fixtures", "audio", "tone.wav")


class LibrosaTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def call(self, *requests):
        lines = "".join(json.dumps({"jsonrpc": "2.0", "id": i, **r}) + "\n" for i, r in enumerate(requests))
        env = {**os.environ, "PYTHONUTF8": "1"}
        proc = subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=lines, capture_output=True,
                              text=True, encoding="utf-8", env=env)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        return [json.loads(line) for line in proc.stdout.splitlines()]

    def invoke(self, cap, settings=None, path=WAV):
        out_dir = tempfile.mkdtemp(dir=self.tmp)
        return self.call({"method": "invoke", "params": {
            "capability": cap, "settings": settings or {},
            "inputs": {"audio": {"path": path, "format": "wav"}}, "output_dir": out_dir,
        }})[0]

    def recording(self, name, *channels, rate=22050):
        path = os.path.join(self.tmp, name)
        with wave.open(path, "wb") as dst:
            dst.setparams((len(channels), 2, rate, 0, "NONE", ""))
            dst.writeframes(b"".join(int(value).to_bytes(2, "little", signed=True)
                                     for frame in zip(*channels) for value in frame))
        return path

    @staticmethod
    def note(hz, seconds=2, rate=22050):
        return [round(16000 * math.sin(2 * math.pi * hz * i / rate)) for i in range(int(seconds * rate))]

    def report(self, cap, path, settings=None):
        (output,) = self.invoke(cap, settings, path)["result"]["outputs"].values()
        with open(output["path"], encoding="utf-8") as f:
            return json.load(f)

    def test_channels_that_cancel_each_other_are_still_heard(self):
        note = self.note(220)
        mirrored = self.recording("mirrored.wav", note, [-value for value in note])
        self.assertAlmostEqual(self.report("audio.analyze.pitch@1", mirrored)["median_hz"], 220, delta=3)

        noise = random.Random(1)
        clicks = [round(noise.uniform(-16000, 16000)) if i % 11025 < 200 else 0 for i in range(22050 * 10)]
        mono = self.report("audio.analyze.beats@1", self.recording("mono.wav", clicks))
        stereo = self.report("audio.analyze.beats@1", self.recording("clicks.wav", clicks, [-v for v in clicks]))
        self.assertAlmostEqual(stereo["tempo_bpm"], 120, delta=4)
        self.assertEqual(stereo["beats_sec"], mono["beats_sec"])

    def test_ordinary_stereo_is_still_mixed(self):
        low, high = self.note(220, 1), self.note(440, 1)
        silent = [0] * len(low)
        path = self.recording("sides.wav", low + silent, silent + high)     # first on the left, then on the right
        frames = [f for f in self.report("audio.analyze.pitch@1", path)["frames"] if f["f0_hz"]]
        self.assertTrue(any(abs(f["f0_hz"] - 220) < 5 for f in frames if f["time_sec"] < 0.9))
        self.assertTrue(any(abs(f["f0_hz"] - 440) < 8 for f in frames if f["time_sec"] > 1.1))

    def test_beats_tempo_and_pitch(self):
        beats = self.invoke("audio.analyze.beats@1")["result"]["outputs"]["beats"]
        self.assertIn("tempo_bpm", beats["props"])
        repeated = self.invoke("audio.analyze.beats@1")["result"]["outputs"]["beats"]
        self.assertEqual(repeated["props"], beats["props"])

        tempo = self.invoke("audio.analyze.tempo@1")["result"]["outputs"]["tempo"]
        self.assertIn("bpm", tempo["props"])

        pitch = self.invoke("audio.analyze.pitch@1", {"min_hz": 100, "max_hz": 1000})["result"]["outputs"]["pitch"]
        self.assertGreater(pitch["props"]["voiced_frames"], 0)
        self.assertGreater(pitch["props"]["median_hz"], 400)

    def test_silence_reports_no_tempo(self):
        path = os.path.join(self.tmp, "silence.wav")
        with wave.open(path, "wb") as dst:
            dst.setparams((1, 2, 22050, 0, "NONE", ""))
            dst.writeframes(bytes(2 * 22050 * 5))
        tempo = self.invoke("audio.analyze.tempo@1", path=path)["result"]["outputs"]["tempo"]
        self.assertEqual(tempo["props"]["bpm"], 0.0)
        beats = self.invoke("audio.analyze.beats@1", path=path)["result"]["outputs"]["beats"]
        self.assertEqual((beats["props"]["tempo_bpm"], beats["props"]["beat_count"]), (0.0, 0))

    def test_tempo_follows_a_90_bpm_click_track(self):
        path = os.path.join(self.tmp, "clicks.wav")
        sample_rate = 22050
        samples_per_beat = sample_rate * 60 // 90
        with wave.open(path, "wb") as dst:
            dst.setparams((1, 2, sample_rate, 0, "NONE", ""))
            click = b"\xff\x7f" + bytes(2 * (samples_per_beat - 1))
            dst.writeframes(click * 12)
        tempo = self.invoke("audio.analyze.tempo@1", path=path)["result"]["outputs"]["tempo"]
        self.assertAlmostEqual(tempo["props"]["bpm"], 90, delta=3)

    def test_pitch_includes_all_frames(self):
        path = os.path.join(self.tmp, "long.wav")
        with wave.open(WAV) as src, wave.open(path, "wb") as dst:
            dst.setparams(src.getparams())
            dst.writeframes(src.readframes(src.getnframes()) * 9)
        res = self.invoke("audio.analyze.pitch@1", {"min_hz": 200, "max_hz": 800}, path)
        with open(res["result"]["outputs"]["pitch"]["path"]) as f:
            report = json.load(f)
        self.assertGreater(report["total_frames"], 500)
        self.assertEqual(len(report["frames"]), report["total_frames"])

    def test_pitch_on_192_khz_audio(self):
        path = os.path.join(self.tmp, "hires.wav")
        with wave.open(path, "wb") as dst:
            dst.setparams((1, 2, 192000, 0, "NONE", ""))
            dst.writeframes(b"".join(
                int(16000 * math.sin(2 * math.pi * 220 * i / 192000)).to_bytes(2, "little", signed=True)
                for i in range(96000)))
        res = self.invoke("audio.analyze.pitch@1", path=path)
        with open(res["result"]["outputs"]["pitch"]["path"]) as f:
            report = json.load(f)
        self.assertAlmostEqual(report["median_hz"], 220, delta=5)
        self.assertAlmostEqual(report["frames"][-1]["time_sec"], 0.5, delta=0.02)


    def test_formats_libsndfile_cannot_read(self):
        import imageio_ffmpeg
        for ext, codec in (("m4a", "aac"), ("aac", "aac"), ("wma", "wmav2")):
            with self.subTest(ext=ext):
                path = os.path.join(self.tmp, f"tone.{ext}")
                subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-nostdin", "-y", "-i", WAV,
                                "-c:a", codec, path], check=True)
                tempo = self.invoke("audio.analyze.tempo@1", path=path)["result"]["outputs"]["tempo"]
                self.assertIn("bpm", tempo["props"])
                beats = self.invoke("audio.analyze.beats@1", path=path)["result"]["outputs"]["beats"]
                self.assertIn("tempo_bpm", beats["props"])
                pitch = self.invoke("audio.analyze.pitch@1", {"min_hz": 100, "max_hz": 1000},
                                    path=path)["result"]["outputs"]["pitch"]
                self.assertGreater(pitch["props"]["median_hz"], 400)

    def test_says_when_a_file_has_no_sound(self):
        path = os.path.join(self.tmp, "notes.m4a")
        with open(path, "w", encoding="utf-8") as f:
            f.write("not a recording")
        reply = self.invoke("audio.analyze.tempo@1", path=path)
        self.assertIn("no sound could be read", reply["error"]["message"])

    def test_pitch_range_can_be_narrow_or_reach_past_the_recording(self):
        path = self.recording("note.wav", self.note(220))
        narrow = self.report("audio.analyze.pitch@1", path, {"min_hz": 200, "max_hz": 240})
        self.assertAlmostEqual(narrow["median_hz"], 220, delta=3)
        phone = self.recording("phone.wav", self.note(220, rate=8000), rate=8000)
        wide = self.report("audio.analyze.pitch@1", phone, {"min_hz": 65, "max_hz": 8000})
        self.assertAlmostEqual(wide["median_hz"], 220, delta=3)

    def test_impossible_pitch_range_says_what_to_change(self):
        for low, high in ((900, 200), (200, 200), (215, 220)):
            with self.subTest(low=low, high=high):
                error = self.invoke("audio.analyze.pitch@1", {"min_hz": low, "max_hz": high})["error"]
                self.assertIn(f"from {low} to {high} Hz", error["message"])
                self.assertIn("max_hz", error["data"]["fix"])


if __name__ == "__main__":
    unittest.main()
