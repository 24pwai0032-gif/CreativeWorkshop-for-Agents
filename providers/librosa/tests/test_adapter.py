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

import imageio_ffmpeg
import numpy as np
import soundfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import mic_sync  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
SPEECH = os.path.join(ROOT, "conformance", "fixtures", "audio", "speech.flac")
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

    def test_says_when_a_file_has_no_sound(self):
        path = os.path.join(self.tmp, "notes.m4a")
        with open(path, "w", encoding="utf-8") as f:
            f.write("not a recording")
        reply = self.invoke("audio.analyze.tempo@1", path=path)
        self.assertIn("no sound could be read", reply["error"]["message"])



RATE = 16000


def talk(seconds, seed):
    """Speech that never says the same thing twice in the same way: short cuts at changing speeds, with pauses."""
    voice, rng, parts, length = soundfile.read(SPEECH, dtype="float32")[0], np.random.default_rng(seed), [], 0
    while length < seconds * RATE:
        size = int(rng.uniform(0.3, 1.2) * RATE)
        cut = voice[(start := rng.integers(len(voice) - size)):start + size]
        cut = np.interp(np.arange(0, size - 1, rng.uniform(0.8, 1.25)), np.arange(size), cut)
        parts += [cut * np.hanning(len(cut)) ** 0.1, np.zeros(int(rng.exponential(0.2) * RATE))]
        length += len(parts[-2]) + len(parts[-1])
    return np.concatenate(parts)[:int(seconds * RATE)].astype(np.float32)


def heard(scene, start, speed, seconds, seed=1):
    """What a camera across the room records of the scene, from a moment on and by its own clock."""
    rng = np.random.default_rng(seed)
    at = (start + speed * np.arange(int(seconds * RATE)) / RATE) * RATE
    sound = np.interp(at, np.arange(len(scene)), scene, left=0, right=0)
    echo = rng.normal(size=RATE // 2) * 10 ** (-3 * np.arange(RATE // 2) / (RATE // 2))
    echo *= 1.5 / np.sqrt((echo ** 2).sum())
    echo[0] = 1
    size = len(sound) + len(echo)
    sound = np.fft.irfft(np.fft.rfft(sound, size) * np.fft.rfft(echo, size), size)[:len(sound)]
    return (0.3 * (sound + rng.normal(size=len(sound)) * sound.std() * 0.3)).astype(np.float32)


class MicSyncTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def file(self, name):
        return os.path.join(self.tmp, name)

    def sound(self, name, samples):
        soundfile.write(self.file(name), samples, RATE, subtype="FLOAT")
        return self.file(name)

    def video(self, samples, *before_sound, name="take.mp4", codec=("-c:v", "libx264", "-c:a", "aac")):
        sound = self.sound("camera.wav", samples)
        subprocess.run([FFMPEG, "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc2=s=64x36:r=10:d={len(samples) / RATE}",
                        *before_sound, "-i", sound, *codec, self.file(name)], check=True, capture_output=True)
        return self.file(name)

    def sync(self, video, audio, **settings):
        out = tempfile.mkdtemp(dir=self.tmp)
        settings = {"camera_volume": 0, "gaps": "camera", "nudge": 0, "bitrate": "192k", **settings}
        outputs = mic_sync.sync(video, audio, settings, out)
        with open(outputs["report"]["path"], encoding="utf-8") as f:
            return outputs["video"], json.load(f)

    def refused(self, video, audio, **settings):
        with self.assertRaises(mic_sync.Stop) as caught:
            self.sync(video, audio, **settings)
        return caught.exception.code

    def listen(self, video):
        out = self.file("listen.wav")
        subprocess.run([FFMPEG, "-v", "error", "-y", "-i", video["path"], "-ar", str(RATE), "-c:a", "pcm_f32le", out],
                       check=True, capture_output=True)
        both = soundfile.read(out, dtype="float32")[0]
        self.assertLess(np.abs(both[:, 0] - both[:, 1]).max(), 0.02)
        return both[:, 0]

    def assertPlaced(self, sound, scene, start, speed=1.0, at=(5, 15)):
        """The finished track holds the recording itself, at the right time, to a tenth of a millisecond."""
        for t in at:
            late, clear = mic_sync._peak(mic_sync._match(sound[t * RATE:(t + 4) * RATE], scene, start + speed * t, speed))
            self.assertLess(abs(late), 1e-4)
            self.assertGreater(clear, 100)

    def test_recording_is_lined_up_and_its_drift_is_taken_out(self):
        scene = talk(150, 1)
        video, report = self.sync(self.video(heard(scene, 12.345, 1.0001, 120)), self.sound("mic.wav", scene))
        self.assertAlmostEqual(report["recording_starts_at_seconds"], -12.345 / 1.0001, delta=0.001)
        self.assertAlmostEqual(report["drift_ms_per_hour"], 360, delta=15)
        self.assertEqual(report["covered_seconds"], [0, 120])
        self.assertAlmostEqual(video["props"]["duration"], 120, delta=0.05)
        self.assertPlaced(self.listen(video), scene, 12.345, 1.0001, at=(1, 60, 115))

    def test_camera_fills_what_the_recording_missed(self):
        scene = talk(60, 2)
        camera, mic = self.video(heard(scene, 0, 1, 60)), self.sound("mic.wav", scene[15 * RATE:45 * RATE])
        video, report = self.sync(camera, mic)
        self.assertAlmostEqual(report["recording_starts_at_seconds"], 15, delta=0.001)
        self.assertAlmostEqual(report["covered_seconds"][1], 45, delta=0.001)
        sound = self.listen(video)
        self.assertPlaced(sound, scene, 0, at=(18, 38))
        levels = [float(np.sqrt((sound[a * RATE:b * RATE] ** 2).mean())) for a, b in ((1, 14), (16, 44), (46, 59))]
        self.assertLess(max(levels) / min(levels), 1.6)       # no jump in loudness where one takes over from the other
        silent = self.listen(self.sync(camera, mic, gaps="silence")[0])
        self.assertLess(np.abs(silent[:14 * RATE]).max(), 1e-3)
        self.assertLess(np.abs(silent[46 * RATE:59 * RATE]).max(), 1e-3)

    def test_sound_that_starts_after_the_picture_keeps_its_place(self):
        scene = talk(40, 3)
        video, report = self.sync(self.video(heard(scene, 4, 1, 25), "-itsoffset", "1.3"), self.sound("mic.wav", scene))
        self.assertAlmostEqual(report["recording_starts_at_seconds"], -2.7, delta=0.002)

    def test_report_stops_with_the_picture_when_sound_runs_longer(self):
        scene = talk(16, 1)
        mic = self.sound("mic.wav", scene)
        video = self.file("long-sound.mp4")
        subprocess.run([FFMPEG, "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=64x36:r=10:d=10",
                        "-i", mic, "-c:v", "libx264", "-c:a", "aac", video], check=True, capture_output=True)
        _, report = self.sync(video, mic)
        self.assertAlmostEqual(report["video_seconds"], 10, delta=0.05)
        self.assertAlmostEqual(report["covered_seconds"][1], 10, delta=0.05)

    def test_nudge_and_camera_volume(self):
        scene = talk(40, 4)
        camera, mic = self.video(heard(scene, 5, 1, 25)), self.sound("mic.wav", scene)
        moved, report = self.sync(camera, mic, nudge=0.2)
        self.assertAlmostEqual(report["recording_starts_at_seconds"], -4.8, delta=0.001)
        self.assertPlaced(self.listen(moved), scene, 4.8)
        alone, both = self.listen(self.sync(camera, mic)[0]), self.listen(self.sync(camera, mic, camera_volume=0.5)[0])
        self.assertGreater(both.std(), 1.03 * alone.std())
        self.assertLessEqual(np.abs(both).max(), 1.05)

    def test_mono_recording_keeps_its_level_in_both_ears(self):
        scene = talk(30, 5)
        video, _ = self.sync(self.video(heard(scene, 3, 1, 20)), self.sound("mic.wav", scene))
        self.assertAlmostEqual(self.listen(video).std() / scene[3 * RATE:23 * RATE].std(), 1, delta=0.05)

    def test_same_files_give_the_same_video_and_other_formats_work(self):
        scene = talk(30, 6)
        camera = self.video(heard(scene, 3, 1, 20), name="take.webm", codec=("-c:v", "libvpx", "-c:a", "libopus"))
        mic = self.sound("mic.wav", scene)
        first, _ = self.sync(camera, mic)
        with open(first["path"], "rb") as a, open(self.sync(camera, mic)[0]["path"], "rb") as b:
            self.assertEqual(a.read(), b.read())
        self.assertPlaced(self.listen(first), scene, 3, at=(5, 14))

    def test_files_that_cannot_be_matched_are_refused(self):
        scene = talk(60, 7)
        camera = self.video(heard(scene, 0, 1, 50))
        paused = np.concatenate([scene[:25 * RATE], scene[33 * RATE:]])
        self.assertEqual(self.refused(camera, self.sound("a.wav", paused)), "audio.sync-broken")
        noise = np.random.default_rng(99).normal(size=40 * RATE).astype(np.float32) * 0.1
        self.assertEqual(self.refused(camera, self.sound("b.wav", noise)), "audio.sync-no-match")
        self.assertEqual(self.refused(camera, self.sound("c.wav", np.zeros(20 * RATE, np.float32))), "audio.sync-silent")
        self.assertEqual(self.refused(camera, self.sound("d.wav", scene[:RATE])), "audio.sync-too-short")
        self.assertEqual(self.refused(self.sound("e.wav", scene), self.sound("f.wav", scene)), "video.no-picture")
        mute = self.file("mute.mp4")
        subprocess.run([FFMPEG, "-v", "error", "-i", camera, "-an", "-c", "copy", mute], check=True, capture_output=True)
        self.assertEqual(self.refused(mute, self.sound("g.wav", scene)), "video.no-sound")
        self.assertEqual(self.refused(camera, mute), "audio.no-sound")

    def test_music_that_repeats_itself_is_refused(self):
        loop = talk(4, 8)
        camera = self.video(heard(np.tile(loop, 10), 9, 1, 12))
        self.assertEqual(self.refused(camera, self.sound("mic.wav", np.tile(loop, 10))), "audio.sync-repeats")

    def test_errors_and_results_reach_the_caller(self):
        scene = talk(20, 9)
        params = {"capability": "video.audio.sync@1", "output_dir": self.tmp,
                  "settings": {"camera_volume": 0, "gaps": "camera", "nudge": 0, "bitrate": "128k"},
                  "inputs": {"video": {"path": self.video(heard(scene, 2, 1, 15))},
                             "audio": {"path": self.sound("mic.wav", scene)}}}
        wrong = {**params, "inputs": {**params["inputs"], "video": params["inputs"]["audio"]}}
        lines = "".join(json.dumps({"jsonrpc": "2.0", "id": n, "method": "invoke", "params": p}) + "\n"
                        for n, p in enumerate((params, wrong)))
        done = subprocess.run([sys.executable, "-I", ADAPTER], input=lines, capture_output=True, text=True, encoding="utf-8")
        good, bad = (json.loads(line) for line in done.stdout.splitlines())
        self.assertEqual(list(good["result"]["outputs"]), ["video", "report"])
        self.assertEqual(bad["error"]["data"]["code"], "video.no-picture")


if __name__ == "__main__":
    unittest.main()
