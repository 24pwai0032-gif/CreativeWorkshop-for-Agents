"""A still made from footage with wide pixels must have the shape players show."""
import json
import os
import subprocess
import sys
import tempfile
import unittest

from imageio_ffmpeg import get_ffmpeg_exe

ADAPTER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "adapter.py")


class ActionPhotoShape(unittest.TestCase):
    def test_footage_with_wide_pixels_is_not_squashed(self):
        with tempfile.TemporaryDirectory() as tmp:
            video = os.path.join(tmp, "wide.mp4")
            subprocess.run([get_ffmpeg_exe(), "-v", "error", "-f", "lavfi", "-i", "color=c=gray:s=240x160:r=10:d=2",
                            "-f", "lavfi", "-i", "color=c=white:s=30x30:r=10:d=2", "-filter_complex",
                            "[0][1]overlay=x=t*100:y=60,setsar=2", "-pix_fmt", "yuv420p", video], check=True)
            request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
                "capability": "video.frames.action-photo@1", "settings": {},
                "inputs": {"video": {"path": video}}, "output_dir": tmp}}
            reply = subprocess.run([sys.executable, "-I", ADAPTER], input=json.dumps(request) + "\n",
                                   capture_output=True, text=True, check=True).stdout
            props = json.loads(reply)["result"]["outputs"]["image"]["props"]
            self.assertEqual((props["width"], props["height"]), (480, 160))


if __name__ == "__main__":
    unittest.main()
