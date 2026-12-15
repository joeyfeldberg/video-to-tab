import sys
import unittest

from video_to_tab import engine
from video_to_tab.__main__ import parser


class EngineTests(unittest.TestCase):
    def test_packaged_engine_reads_declared_setup(self):
        setup = engine.declared_setup({"kind": "youtube", "title": "Drop D"}, "Capo 2")
        self.assertEqual(setup["tuning_low_to_high"], [38, 45, 50, 55, 59, 64])
        self.assertEqual(setup["capo"], 2)

    def test_downloader_uses_running_python(self):
        self.assertEqual(engine.youtube_command[:3], [sys.executable, "-m", "yt_dlp"])

    def test_cli_accepts_local_prepare(self):
        args = parser().parse_args(
            ["prepare", "clip.mp4", "--work-dir", "out", "--setup-provider", "local"]
        )
        self.assertEqual(args.command, "prepare")
        self.assertEqual(args.setup_provider, "local")
