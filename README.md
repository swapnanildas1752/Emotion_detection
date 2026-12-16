# Facial Expression Classifier

This project uses a small convolutional network to classify seven facial expressions from 48 × 48 grayscale images. The webcam demo uses OpenCV to find faces and draws the predicted label above each one.

## Sample output

![Webcam display with three illustrated faces labeled Neutral, Happy and Surprised](demo/expression-preview.png)

The preview uses illustrated faces, simulated face boxes, and a model trained on variations of the drawings.

## Training results

![Baseline training and validation accuracy and loss over 50 epochs](imgs/accuracy.png)

In the baseline FER2013 run, training accuracy reached about 86% while validation accuracy leveled off near 63%. Validation loss rose before training ended, a sign of overfitting. This version tracks validation loss, saves the best checkpoint, and evaluates it on a separate test split.

## Reproduce the pipeline

Use Python 3.11. Run these commands from the repository root on macOS or Linux.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

### Run the webcam

Use a compatible local checkpoint. Press **q** to exit the camera window.

```bash
python src/emotions.py --mode display --weights model.weights.h5
```

### Train and evaluate

With `fer2013.csv` in the repository root, run the converter, train the model, and evaluate the saved checkpoint.

```bash
python src/dataset_prepare.py
python src/emotions.py --mode train --epochs 50
python src/emotions.py --mode evaluate
```

| FER2013 split | Folder | Used for |
| --- | --- | --- |
| `Training` | `data/train/` | Fitting the CNN |
| `PublicTest` | `data/validation/` | Selecting the checkpoint with the lowest validation loss |
| `PrivateTest` | `data/test/` | Measuring held-out loss and accuracy |

The [converter](src/dataset_prepare.py) reads the `emotion`, `pixels`, and `Usage` columns. A CSV without `Usage` needs all 35,887 rows in the original FER2013 order. The [trainer and webcam demo](src/emotions.py) use the same class order and pixel scaling. Training checks that every class has images and saves `model.weights.h5` and `plot.png`.

If you have data from the older two-folder layout, reconvert with `python src/dataset_prepare.py --output data/fer2013` and pass `--data data/fer2013` during training and evaluation.

## License

Original CNN and webcam implementation by Atul Balaji. See the [MIT license](LICENSE).
