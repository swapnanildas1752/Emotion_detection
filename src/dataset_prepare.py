"""Convert the FER2013 CSV into the class directories used for training."""
import argparse
import csv
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
# FER2013 label numbers differ from the alphabetical class order in Keras.
LABELS = ("angry", "disgusted", "fearful", "happy", "sad", "surprised", "neutral")
SPLITS = {"Training": "train", "PublicTest": "validation", "PrivateTest": "test"}
TRAIN_ROWS = 28_709
VALIDATION_ROWS = 3_589


def prepare(source, destination):
    """Build a fresh directory, keeping existing data and partial imports separate."""
    if destination.exists():
        raise FileExistsError(f"{destination} already exists. Choose a new --output.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    with source.open(encoding="utf-8-sig", newline="") as handle, TemporaryDirectory(
        dir=destination.parent
    ) as temporary:
        rows = csv.DictReader(handle)
        if not {"pixels", "emotion"}.issubset(rows.fieldnames or []):
            raise ValueError("Expected FER2013 columns emotion and pixels.")
        has_usage = "Usage" in rows.fieldnames
        test_start = TRAIN_ROWS + VALIDATION_ROWS
        expected_rows = test_start + VALIDATION_ROWS
        data = Path(temporary) / "data"
        for split in SPLITS.values():
            for label in LABELS:
                (data / split / label).mkdir(parents=True)
        for index, row in enumerate(rows):
            try:
                number = int(row["emotion"])
                if not 0 <= number < len(LABELS):
                    raise ValueError("emotion must be between 0 and 6")
                label = LABELS[number]
                if has_usage:
                    split = SPLITS[(row["Usage"] or "").strip()]
                elif index < TRAIN_ROWS:
                    split = "train"
                elif index < test_start:
                    split = "validation"
                elif index < expected_rows:
                    split = "test"
                else:
                    raise ValueError("nonstandard CSV requires a Usage column")
                pixels = bytes(map(int, (row["pixels"] or "").split()))
                if len(pixels) != 48 * 48:
                    raise ValueError("expected 2304 grayscale pixels")
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"Invalid FER2013 row {rows.line_num}: {exc}") from exc
            target = data / split / label / f"im{counts[split, label]}.png"
            Image.frombytes("L", (48, 48), pixels).save(target)
            counts[split, label] += 1
        if not counts:
            raise ValueError("No image rows found.")
        if not has_usage and sum(counts.values()) != expected_rows:
            raise ValueError(
                f"Without Usage, expected {expected_rows:,} rows in original FER2013 order. "
                "Add the Usage column for a subset or a custom dataset."
            )
        data.rename(destination)
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=ROOT / "fer2013.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "data")
    args = parser.parse_args()
    try:
        counts = prepare(args.csv, args.output)
    except (ValueError, OSError, csv.Error) as exc:
        parser.error(str(exc))
    for group in SPLITS.values():
        print(group, sum(counts[group, label] for label in LABELS))
