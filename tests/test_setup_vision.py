import json
from pathlib import Path
import subprocess
import unittest
from unittest.mock import patch

from video_to_tab import engine, setup_vision as vision
from video_to_tab.__main__ import estimate_setup


VIDEO = Path("tutorial.mp4")


def estimate(capo=None, provider="local"):
    declared = {
        "capo": capo,
        "tuning_low_to_high": engine.standard_tuning,
        "evidence": [],
    }
    return estimate_setup(VIDEO, None, None, declared, provider, "test-key", engine)[0]


class CapoTests(unittest.TestCase):
    def test_only_explicit_labels_count(self):
        for label, fret in [
            ("Capo fret3 , |", 3),
            ("Capo on the 5th fret", 5),
            ("CAPO: 2", 2),
            ("No capo", 0),
            ("Without a capo", 0),
        ]:
            with self.subTest(label=label):
                self.assertEqual(vision.capo_labels(label), {fret})
        self.assertEqual(
            vision.capo_labels(
                "Capo\n3\nTempo = 58\nE|--0--3--5--|\nCapo 2 or 3\nCapo 58"
            ),
            set(),
        )

    @patch("video_to_tab.setup_vision.subprocess.run")
    def test_duplicate_crops_cannot_confirm_a_fret(self, run):
        def strip(index):
            return f"frame:{index}  pts:0  pts_time:0\nlavfi.ocr.text=J =58\nCapo fret 3 ;\n".encode()

        run.return_value.stdout = strip(0) + strip(7)
        self.assertEqual(vision.opening_labels(VIDEO), [3])
        self.assertIsNone(estimate()["blind_setup"]["capo"])
        run.return_value.stdout += strip(14)
        self.assertEqual(estimate()["suggested_setup"]["capo"], 3)

    @patch("video_to_tab.setup_vision.observe_capo")
    @patch("video_to_tab.setup_vision.opening_labels", return_value=[3, 3])
    def test_local_labels_skip_remote_request_and_respect_metadata(
        self, labels, remote
    ):
        self.assertEqual(estimate(capo=0, provider="openai")["blind_setup"]["capo"], 0)
        labels.assert_not_called()
        result = estimate(provider="openai")
        self.assertEqual(result["setup_estimation"]["local_capo_label"], 3)
        self.assertEqual(result["suggested_setup"]["capo_confidence"], "observed")
        self.assertEqual(result["blind_setup"]["capo"], 3)
        remote.assert_not_called()

    @patch(
        "video_to_tab.setup_vision.subprocess.run",
        side_effect=subprocess.CalledProcessError(1, "ffmpeg"),
    )
    def test_missing_ocr_leaves_capo_unknown_and_allows_hardware_review(self, run):
        self.assertIsNone(estimate()["blind_setup"]["capo"])
        with patch.object(
            vision, "observe_capo", return_value=(4, ["Hardware visible."])
        ):
            self.assertEqual(estimate(provider="openai")["blind_setup"]["capo"], 4)

    @patch("video_to_tab.setup_vision.opening_labels", return_value=[3, 3, 2])
    def test_conflicting_labels_are_not_a_majority_vote(self, labels):
        self.assertIsNone(estimate()["blind_setup"]["capo"])
        with patch.object(
            vision, "observe_capo", return_value=(2, ["Hardware visible."])
        ):
            self.assertIsNone(estimate(provider="openai")["blind_setup"]["capo"])

    @patch(
        "video_to_tab.setup_vision.sample_frames", return_value=[b"first", b"second"]
    )
    @patch("video_to_tab.setup_vision.requests.post")
    def test_remote_label_is_independent_of_cropped_hardware(self, post, frames):
        rows = [
            dict(
                frame=i,
                capo_label="Capo fret 5",
                view="unclear",
                fret=None,
                anchor_fret=None,
                **dict.fromkeys(vision.LANDMARKS, []),
            )
            for i in (1, 2)
        ]

        def review():
            post.return_value.status_code = 200
            post.return_value.json.return_value = {
                "status": "completed",
                "output": [
                    {
                        "type": "message",
                        "content": [
                            {
                                "type": "output_text",
                                "text": json.dumps({"observations": rows}),
                            }
                        ],
                    }
                ],
            }
            return vision.observe_capo(VIDEO, "test-key", engine.default_model)[0]

        self.assertEqual(review(), 5)
        rows[1]["capo_label"] = ""
        self.assertIsNone(review())
        for row in rows:
            row.update(
                view="bare",
                fret=0,
                tuning_post=[100, 500],
                nut=[200, 500],
                first_wire=[250, 500],
                fifth_wire=[425, 500],
            )
        self.assertIsNone(review())
        rows[0]["capo_label"] = ""
        self.assertEqual(review(), 0)
