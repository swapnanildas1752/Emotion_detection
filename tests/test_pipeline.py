import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np
from PIL import Image

from src.dataset_prepare import prepare
from src.emotions import CASCADE, CLASSES, face_batch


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
        prepare(self.source, self.output)
        for name in ("test/neutral", "train/sad", "test/surprised"):
            with Image.open(self.output / name / "im0.png") as im:
                self.assertEqual(im.size, (48, 48))
                self.assertEqual(im.getpixel((0, 0)), 127)
        self.assertEqual(CLASSES[4:], ["neutral", "sad", "surprised"])
        with self.assertRaises(FileExistsError):
            prepare(self.source, self.output)

    def test_incomplete_row_creates_no_dataset(self):
        self.source.write_text("emotion,pixels\n0,1 2 3\n")
        with self.assertRaisesRegex(ValueError, "2304"):
            prepare(self.source, self.output)
        self.assertFalse(self.output.exists())

    def test_inference_matches_training_scale(self):
        batch = face_batch(np.full((24, 39), 255, dtype=np.uint8))
        self.assertEqual(batch.shape, (1, 48, 48, 1))
        self.assertEqual(batch.dtype, np.float32)
        self.assertTrue(np.all(batch == 1))
        self.assertFalse(cv2.CascadeClassifier(str(CASCADE)).empty())
