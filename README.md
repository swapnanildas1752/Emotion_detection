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
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

### Run the webcam with pretrained weights

The [face detector](src/haarcascade_frontalface_default.xml) is included. Download Atul Balaji’s [original `model.h5` checkpoint](https://drive.google.com/file/d/1FUn0XNOzf-nQV7QjbBPA6-8GLoHNNgv-/view?usp=sharing) and save it in the repository root. The [upstream project](https://github.com/atulapra/Emotion-detection#basic-usage) provides this checkpoint for the webcam demo. This path only requires the weights and a webcam after setup.

```bash
python src/emotions.py --mode display --weights model.h5
```

Press **q** in the camera window to exit. For a fresh held-out test score, train new weights using the split below. The historical checkpoint used a different validation split.

### Train and evaluate on FER2013

Download the [FER2013 CSV from Kaggle](https://www.kaggle.com/datasets/deadskull7/fer2013) or get the archive from the [original competition](https://www.kaggle.com/competitions/challenges-in-representation-learning-facial-expression-recognition-challenge/data).

1. Extract `fer2013.csv` into the repository root. The CSV has `emotion` labels, 2,304 space-separated `pixels` per row, and a `Usage` column for the original splits.
2. Run the converter once. You can skip it if your prepared dataset already has separate training, validation and test folders.
3. Train the model, score the saved checkpoint on the held-out test split, then launch the camera demo.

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
