import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

from src.dataset_prepare import prepare
from src.emotions import CASCADE, CLASSES, evaluate, face_batch, train


class PipelineTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.source = Path(tmp.name) / "faces.csv"
        self.output = Path(tmp.name) / "images"

    def test_csv_label_order_and_split(self):
        pixels = " ".join(["127"] * 2304)
        with self.source.open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["emotion", "pixels", "Usage"])
            writer.writerows([(6, pixels, "PublicTest"), (4, pixels, "Training"),
                              (5, pixels, "PrivateTest")])
        counts = prepare(self.source, self.output)
        self.assertEqual(counts, {("validation", "neutral"): 1, ("train", "sad"): 1,
                                  ("test", "surprised"): 1})
        for name in ("validation/neutral", "train/sad", "test/surprised"):
            with Image.open(self.output / name / "im0.png") as im:
                self.assertEqual(im.size, (48, 48))
                self.assertEqual(im.getpixel((0, 0)), 127)
        self.assertEqual(CLASSES[4:], ["neutral", "sad", "surprised"])
        with self.assertRaises(FileExistsError):
            prepare(self.source, self.output)

    def test_csv_without_usage_uses_original_row_boundaries(self):
        pixels = " ".join(["127"] * 2304)
        with self.source.open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["emotion", "pixels"])
            writer.writerows((label, pixels) for label in range(4))
        with patch.multiple("src.dataset_prepare", TRAIN_ROWS=2, VALIDATION_ROWS=1):
            counts = prepare(self.source, self.output)
        self.assertEqual(counts, {("train", "angry"): 1, ("train", "disgusted"): 1,
                                  ("validation", "fearful"): 1, ("test", "happy"): 1})

    def test_csv_without_usage_rejects_subsets(self):
        self.source.write_text("emotion,pixels\n0," + " ".join(["127"] * 2304) + "\n")
        with self.assertRaisesRegex(ValueError, "Add the Usage column"):
            prepare(self.source, self.output)
        self.assertFalse(self.output.exists())

    def test_incomplete_row_creates_no_dataset(self):
        self.source.write_text("emotion,pixels\n0,1 2 3\n")
        with self.assertRaisesRegex(ValueError, "2304"):
            prepare(self.source, self.output)
        self.assertFalse(self.output.exists())

    def test_training_and_evaluation_reject_empty_class_folders(self):
        pixels = " ".join(["127"] * 2304)
        with self.source.open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["emotion", "pixels", "Usage"])
            writer.writerows((label, pixels, "Training") for label in range(7))
            writer.writerows([(3, pixels, "PublicTest"), (3, pixels, "PrivateTest")])
        prepare(self.source, self.output)
        weights = self.output / "model.weights.h5"
        (self.output / "validation" / "angry" / "notes.txt").touch()
        with self.assertRaisesRegex(ValueError, r"validation.*angry"):
            train(self.output, weights, 1)
        with self.assertRaisesRegex(ValueError, r"test.*angry"):
            evaluate(self.output, weights)
        self.assertFalse(weights.exists())

    def test_inference_matches_training_scale(self):
        batch = face_batch(np.full((24, 39), 255, dtype=np.uint8))
        self.assertEqual(batch.shape, (1, 48, 48, 1))
        self.assertEqual(batch.dtype, np.float32)
        self.assertTrue(np.all(batch == 1))
        self.assertFalse(cv2.CascadeClassifier(str(CASCADE)).empty())
