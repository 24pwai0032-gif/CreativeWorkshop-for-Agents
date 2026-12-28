"""Provider tests for librosa adapter."""
import json
import math
import os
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
                key = self.invoke("audio.analyze.key@1", path=path)["result"]["outputs"]["key"]
                self.assertTrue(key["props"]["name"].startswith("A "))  # one note: no third tells major from minor

    def test_says_when_a_file_has_no_sound(self):
        path = os.path.join(self.tmp, "notes.m4a")
        with open(path, "w", encoding="utf-8") as f:
            f.write("not a recording")
        reply = self.invoke("audio.analyze.tempo@1", path=path)
        self.assertIn("no sound could be read", reply["error"]["message"])

    def piece(self, name, tonic, scale, sample_rate=22050, drums=False):
        """Eight bars of I IV V I (i iv V i in minor) under a scale melody, with overtones, like a short song."""
        import numpy as np
        steps = [0, 2, 4, 5, 7, 9, 11] if scale == "major" else [0, 2, 3, 5, 7, 8, 11]
        def hz(degree):
            return 440 * 2 ** ((48 + tonic + steps[degree % 7] + 12 * (degree // 7) - 69) / 12)
        melody = [0, 1, 2, 3, 4, 3, 2, 1, 0, 2, 4, 6, 7, 4, 2, 0]
        t = np.arange(sample_rate // 2) / sample_rate
        parts = []
        for bar, chord in enumerate([(0, 2, 4), (3, 5, 7), (4, 6, 8), (0, 2, 4)] * 2):
            for half in range(2):
                tones = [hz(d) for d in chord] + [hz(melody[2 * bar + half] + 7)]
                note = sum(a * np.sin(2 * np.pi * f * h * t) for f in tones
                           for h, a in ((1, 1.0), (2, 0.5), (3, 0.3)) if f * h < sample_rate / 2)
                note = note * np.exp(-2.5 * t)
                if drums:  # a noise hit on every beat
                    hit = sample_rate // 20
                    note[:hit] += np.random.default_rng(2 * bar + half).uniform(-3, 3, hit)
                parts.append(note)
        y = np.concatenate(parts)
        path = os.path.join(self.tmp, name)
        with wave.open(path, "wb") as dst:
            dst.setparams((1, 2, sample_rate, 0, "NONE", ""))
            dst.writeframes((y / np.abs(y).max() * 0.8 * 32767).astype("<i2").tobytes())
        return path

    def test_key_of_short_pieces_in_major_and_minor(self):
        for tonic, scale, name, camelot, sample_rate, drums in (
                (0, "major", "C major", "8B", 22050, False),
                (9, "minor", "A minor", "8A", 44100, True),
                (6, "major", "F\u266f major", "2B", 48000, False),
                (3, "minor", "E\u266d minor", "2A", 8000, False),
                (10, "major", "B\u266d major", "6B", 22050, True),
                (8, "minor", "G\u266f minor", "1A", 16000, False)):
            with self.subTest(name=name):
                path = self.piece(f"{tonic}-{scale}.wav", tonic, scale, sample_rate, drums)
                key = self.invoke("audio.analyze.key@1", path=path)["result"]["outputs"]["key"]
                self.assertEqual((key["props"]["name"], key["props"]["camelot"]), (name, camelot))
                self.assertGreater(key["props"]["confidence"], 0.6)

    def test_key_report_ranks_all_24_keys_the_same_way_every_time(self):
        path = self.piece("g-major.wav", 7, "major")
        first = self.invoke("audio.analyze.key@1", path=path)["result"]["outputs"]["key"]
        with open(first["path"], encoding="utf-8") as f:
            report = json.load(f)
        self.assertEqual((report["key"], report["scale"], report["name"], report["camelot"]),
                         ("G", "major", "G major", "9B"))
        scores = [entry["score"] for entry in report["scores"]]
        self.assertEqual(len({entry["name"] for entry in report["scores"]}), 24)
        self.assertEqual(len({entry["camelot"] for entry in report["scores"]}), 24)
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertEqual((report["scores"][0]["name"], report["confidence"]), (report["name"], scores[0]))
        self.assertEqual((report["sample_rate"], report["duration_sec"]), (22050, 8.0))
        again = self.invoke("audio.analyze.key@1", path=path)["result"]["outputs"]["key"]
        with open(first["path"], "rb") as a, open(again["path"], "rb") as b:
            self.assertEqual(a.read(), b.read())

    def test_key_refuses_silence_and_clips_under_a_second(self):
        silent = os.path.join(self.tmp, "silent.wav")
        with wave.open(silent, "wb") as dst:
            dst.setparams((1, 2, 22050, 0, "NONE", ""))
            dst.writeframes(bytes(2 * 22050 * 3))
        self.assertIn("the recording is silent", self.invoke("audio.analyze.key@1", path=silent)["error"]["message"])
        short = os.path.join(self.tmp, "short.wav")
        with wave.open(WAV) as src, wave.open(short, "wb") as dst:
            dst.setparams(src.getparams())
            dst.writeframes(src.readframes(src.getframerate() // 2))
        self.assertIn("at least 1 second", self.invoke("audio.analyze.key@1", path=short)["error"]["message"])


if __name__ == "__main__":
    unittest.main()
