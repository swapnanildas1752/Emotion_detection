# Facial expression classification on FER2013

This project trains a convolutional network to classify a 48 × 48 grayscale face crop into seven FER2013 expression categories. The webcam demo uses OpenCV to find faces, then displays the highest-scoring class for each crop. These labels describe visual patterns in the dataset and cannot establish how someone feels.

## Sample output

![OpenCV output with three illustrated faces labeled Neutral, Happy and Surprised](demo/expression-preview.png)

The OpenCV preview above uses drawings, simulated face boxes and a CNN trained on variations of those drawings. The chart below shows the original FER2013 training run.

## What the training curves show

![Training accuracy keeps rising as validation accuracy levels off near 63 percent](imgs/accuracy.png)

In the original run, training accuracy reached about 86% while validation accuracy plateaued near 63%. Validation loss began climbing well before the final epoch. That gap suggests overfitting. The chart records the historical run. Results will vary with new weights.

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
2. Run the converter once. If you already have prepared images in the layout below, skip this step.
3. Train the model, then launch the camera demo. Press **q** in its window to exit.

```bash
python src/dataset_prepare.py
python src/emotions.py --mode train --epochs 50
python src/emotions.py --mode display
```

The [converter](src/dataset_prepare.py) builds `data/train` and `data/test` with a directory for each class. It reads FER2013 label numbers in dataset order. The [trainer and demo](src/emotions.py) share alphabetical output order — angry, disgusted, fearful, happy, neutral, sad, surprised — and scale pixels to the range 0–1.

To reproduce the original split, `Training` rows go to train and both `PublicTest` and `PrivateTest` go to validation. Without a `Usage` column, the converter assumes the first 28,709 rows are training images. This setup leaves no independent test set. Reserve a separate holdout if you need a final evaluation.

## Files and options

- Training saves `model.weights.h5` and `plot.png`. Use `--epochs 1` for a short check.
- For a different location, pass `--csv` and a fresh `--output` to the converter, then pass that directory as `--data` to training. Existing output directories are preserved.
- Display mode only needs the detector, trained weights and a camera. Pass `--weights` for a compatible local file or `--camera 1` for another device.

The [MIT license](LICENSE) credits the original author, Atul Balaji.
