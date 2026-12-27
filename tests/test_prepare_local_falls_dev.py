import csv
import hashlib
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import prepare_local_falls_dev as dev


class PrepareLocalFallsDevTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.workspace = Path(temporary.name)
        self.datasets = self.workspace / "datasets"
        self.root = self.datasets / "omnifall"
        self.output = self.workspace / "out"
        self.root.mkdir(parents=True)
        self.write("revision", dev.REVISION + "\n")
        self.csv("labels/label2id.csv", [("label", "id"), ("walk", 0), ("fall", 1), ("fallen", 2)])
        self.validation = {
            "room_a/clip": [(0, 0, 1), (1, 1, 3), (2, 3, 10.02)],
            "room_b/clip": [(1, 0, 2), (0, 2, 5), (1, 5, 6), (0, 6, 10)],
            "room_a/adl": [(0, 0, 10)],
            "room_b/adl": [(0, 0, 10)],
        }
        for dataset in dev.DATASETS:
            self.csv(
                f"splits/cs/{dataset}/val.csv", [("path",), *((key,) for key in self.validation)]
            )
            for split in ("train", "test"):
                self.csv(f"splits/cs/{dataset}/{split}.csv", [("path",), (f"{split}/video",)])
            self.make_annotations(dataset)
            for key in (*self.validation, "train/video", "test/video", "unlisted/video"):
                self.write(f"videos/{dataset}/video/{key}.mp4", "")

    def write(self, relative, contents):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(contents, encoding="utf-8")
        return path

    def csv(self, relative, rows):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="") as stream:
            csv.writer(stream).writerows(rows)

    def make_annotations(self, dataset, *, extra=(), test_subject=3):
        rows = [("path", "label", "start", "end", "subject", "cam", "dataset")]
        for key, spans in self.validation.items():
            subject = 0 if key == "room_a/clip" else 2
            rows.extend(
                (key, label, start, end, subject, 1, dataset) for label, start, end in spans
            )
        rows.extend(
            [
                ("train/video", 0, "unused", "unused", 0, 1, dataset),
                ("test/video", 0, "unused", "unused", test_subject, 1, dataset),
                ("unlisted/video", 0, 0, 10, 4, 1, dataset),
            ]
        )
        rows.extend(extra)
        self.csv(f"labels/{dataset}.csv", rows)

    def read_manifest(self, *, per_kind=None, probe=None):
        with patch.object(
            dev, "_duration_seconds", side_effect=probe, return_value=10.0
        ) as duration:
            manifest = dev.prepare(self.datasets, self.output, per_kind)
        return json.loads(manifest.read_text(encoding="utf-8")), duration

    def test_inventory_uses_only_validation_and_preserves_distinct_transitions(self):
        manifest, duration = self.read_manifest()
        self.assertEqual(len(manifest["clips"]), 16)
        self.assertEqual(duration.call_count, 16)
        expected_paths = {
            f"{dataset}/video/{key}.mp4" for dataset in dev.DATASETS for key in self.validation
        }
        self.assertEqual(
            {
                call.args[0].relative_to(self.root / "videos").as_posix()
                for call in duration.call_args_list
            },
            expected_paths,
        )
        self.assertEqual(manifest["omnifall_revision"], dev.REVISION)
        revision_digest = hashlib.sha256((self.root / "revision").read_bytes()).hexdigest()
        self.assertEqual(manifest["source_sha256"]["omnifall/revision"], revision_digest)
        self.assertEqual(len(manifest["source_sha256"]), 18)
        grouping = manifest["split_grouping"]["le2i"]
        self.assertEqual(grouping["val"]["known_subjects"], ["2"])
        self.assertEqual(grouping["val"]["unknown_subject_paths"], 1)
        self.assertEqual(grouping["train"]["unknown_subject_paths"], 1)
        for report, clip in manifest["clips"].items():
            target = self.output / "inputs" / Path(report).with_suffix(".mp4")
            self.assertTrue(target.is_symlink())
            self.assertEqual(target.resolve(), self.datasets / clip["video"])
            if clip["recording"] == "room_a/clip":
                self.assertEqual(clip["truth_s"], [[1.0, 3.0]])
                self.assertEqual(clip["annotation_end_s"], 10.02)
                self.assertIsNone(clip["subject"])
            elif clip["recording"] == "room_b/clip":
                self.assertEqual(clip["truth_s"], [[0.0, 2.0], [5.0, 6.0]])
            else:
                self.assertEqual(clip["truth_s"], [])

    def test_capped_selection_is_repeatable_and_records_omitted_paths(self):
        result, _ = self.read_manifest(per_kind=1)
        for dataset in dev.DATASETS:
            self.csv(
                f"splits/cs/{dataset}/val.csv",
                [("path",), *((key,) for key in reversed(self.validation))],
            )
        repeated, _ = self.read_manifest(per_kind=1)
        self.assertEqual(len(result["clips"]), 8)
        self.assertEqual(result["clips"], repeated["clips"])
        self.assertEqual(result["selection"], repeated["selection"])
        self.assertEqual(len(result["selection"]["unselected"]), 8)
        for counts in result["selection"]["selected_counts"].values():
            self.assertEqual(counts, {"positive": 1, "negative": 1})

    def test_rejects_bad_revision_split_paths_and_subject_overlap(self):
        cases = [
            ("revision", "unrelated\n", "expected pinned"),
            ("splits/cs/le2i/val.csv", "path\n../room_a/clip\n", "unsafe"),
            ("splits/cs/le2i/val.csv", "path\nroom_a/clip\nroom_a/clip\n", "duplicate recording"),
            ("splits/cs/le2i/val.csv", "path\ntest/video\n", "also occurs in another split"),
        ]
        for path, content, expected in cases:
            with self.subTest(path=path, expected=expected):
                original = (self.root / path).read_bytes()
                self.write(path, content)
                with self.assertRaisesRegex(ValueError, expected):
                    self.read_manifest()
                (self.root / path).write_bytes(original)
        self.make_annotations("le2i", test_subject=2)
        with self.assertRaisesRegex(ValueError, "subjects cross splits"):
            self.read_manifest()
        self.assertFalse(self.output.exists())

    def test_rejects_duplicate_conflicting_and_unknown_label_rows(self):
        for label, expected in [(1, "duplicate"), (0, "conflicting"), (99, "inconsistent")]:
            with self.subTest(label=label):
                self.make_annotations("le2i", extra=[("room_a/clip", label, 1, 3, 0, 1, "le2i")])
                with self.assertRaisesRegex(ValueError, expected):
                    self.read_manifest()
        self.make_annotations("le2i", extra=[("room_a/clip", 1, 1, 3, 2, 1, "le2i")])
        with self.assertRaisesRegex(ValueError, "conflicting subject"):
            self.read_manifest()

    def test_records_exclusions_for_missing_video_and_invalid_timing(self):
        (self.root / "videos/le2i/video/room_a/adl.mp4").unlink()
        self.validation["room_a/clip"] = [(1, 0, 3), (0, 6, 10)]
        self.validation["room_b/adl"] = [(0, 0, 2), (0, 8, 10)]
        self.make_annotations("le2i")

        def duration(path):
            if "occu" in path.parts and path.parent.name == "room_b":
                return 0.9 if path.name == "clip.mp4" else 9.0
            if "edf" in path.parts and path.name == "adl.mp4" and path.parent.name == "room_b":
                raise dev.ExcludedClip("invalid_duration", "no duration")
            return 10.0

        manifest, _ = self.read_manifest(probe=duration)
        exclusions = {(row["dataset"], row["recording"]): row for row in manifest["exclusions"]}
        self.assertEqual(exclusions["le2i", "room_a/adl"]["reason"], "missing_video")
        self.assertIn("unlabeled interval 2.0s–8.0s", exclusions["le2i", "room_b/adl"]["detail"])
        self.assertIn("unlabeled interval 3.0s–6.0s", exclusions["le2i", "room_a/clip"]["detail"])
        self.assertIn("fall transition exceeds", exclusions["occu", "room_b/clip"]["detail"])
        self.assertIn("annotation ends", exclusions["occu", "room_b/adl"]["detail"])
        self.assertEqual(exclusions["edf", "room_b/adl"]["reason"], "invalid_duration")

    def test_rejects_video_symlinks_and_preserves_unexpected_output(self):
        path = self.root / "videos/le2i/video/room_a/clip.mp4"
        path.unlink()
        path.symlink_to(self.root / "videos/le2i/video/test/video.mp4")
        with self.assertRaisesRegex(ValueError, "expected an original local prepared video"):
            self.read_manifest()
        path.unlink()
        path.touch()
        self.read_manifest()
        extra = self.output / "inputs" / "keep.mp4"
        extra.write_text("keep", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "unexpected input"):
            self.read_manifest()
        self.assertEqual(extra.read_text(encoding="utf-8"), "keep")

    def test_ffprobe_reports_missing_and_invalid_duration(self):
        for output in ("N/A", "nan", "-0.1", "0"):
            with self.subTest(output=output), patch.object(dev.subprocess, "run") as run:
                run.return_value = subprocess.CompletedProcess("ffprobe", 0, output, "")
                with self.assertRaisesRegex(dev.ExcludedClip, "video stream duration"):
                    dev._duration_seconds(self.root / "video.mp4")
        with (
            patch.object(dev.subprocess, "run", side_effect=FileNotFoundError),
            self.assertRaises(FileNotFoundError),
        ):
            dev._duration_seconds(self.root / "video.mp4")


if __name__ == "__main__":
    unittest.main()
