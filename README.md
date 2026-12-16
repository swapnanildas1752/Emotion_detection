# Facial expression classification on FER2013

This project trains a convolutional network to classify a 48 × 48 grayscale face crop into seven FER2013 expression categories. The webcam demo uses OpenCV to find faces, then displays the highest-scoring class for each crop. These labels describe visual patterns in the dataset and cannot establish how someone feels.

## Sample output

![OpenCV output with three illustrated faces labeled Neutral, Happy and Surprised](demo/expression-preview.png)

The OpenCV preview above uses drawings, simulated face boxes and a CNN trained on variations of those drawings. The chart below shows the original FER2013 training run.

## What the training curves show

![Training accuracy keeps rising as validation accuracy levels off near 63 percent](imgs/accuracy.png)

In the original run, training accuracy reached about 86% while validation accuracy plateaued near 63%. Validation loss began climbing well before the final epoch. That gap suggests overfitting. The chart records the historical run, before the split and checkpoint changes below.

## Reproduce the pipeline

Use Python 3.11 in a fresh environment. From the repository root on macOS or Linux, run the following commands.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

The [face detector](src/haarcascade_frontalface_default.xml) is included. You supply the FER2013 CSV or prepared images and train the expression model locally. No weights are bundled.

1. Put `fer2013.csv` in the repository root. Each row needs an integer `emotion` and 2,304 space-separated `pixels`.
2. Run the converter once. You can skip it if your prepared dataset already has separate training, validation and test folders.
3. Train the model, evaluate on the held-out test split, then launch the camera demo. Press **q** in its window to exit.

```bash
python src/dataset_prepare.py
python src/emotions.py --mode train --epochs 50
python src/emotions.py --mode evaluate
python src/emotions.py --mode display
```

| FER2013 `Usage` | Prepared folder | Used for |
| --- | --- | --- |
| `Training` | `data/train/` | Fitting the model |
| `PublicTest` | `data/validation/` | Selecting the checkpoint |
| `PrivateTest` | `data/test/` | Held-out loss and accuracy |

Each split contains a directory for each of the seven classes. Training checks for images in every training and validation class. Evaluation checks every test class. The [trainer and demo](src/emotions.py) share the alphabetical class order (angry, disgusted, fearful, happy, neutral, sad, surprised) and scale pixels to the range 0–1.

The [converter](src/dataset_prepare.py) uses the `Usage` column to assign splits. A CSV without `Usage` needs all 35,887 rows in original FER2013 order (28,709 training, 3,589 validation, 3,589 test).

**Updating from the older two-folder layout?** Reconvert the original CSV to a fresh directory with `python src/dataset_prepare.py --output data/fer2013`. Pass `--data data/fer2013` to both training and evaluation. Retrain before reporting held-out accuracy because the older pipeline used both test splits for validation.

## Files and options

- Training saves the weights from the epoch with the lowest validation loss to `model.weights.h5` and writes all training curves to `plot.png`. Use `--epochs 1` for a short check.
- For a different location, pass `--csv` and a fresh `--output` to the converter, then pass that directory as `--data` to training and evaluation. Existing output directories are preserved.
- Display mode only needs the detector, trained weights and a camera. Pass `--weights` for a compatible local file or `--camera 1` for another device.

The [MIT license](LICENSE) credits the original author, Atul Balaji.
