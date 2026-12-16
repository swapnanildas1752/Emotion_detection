"""Train a FER2013 expression classifier or display predictions on a webcam."""
import argparse
from pathlib import Path

import numpy as np

if __package__:
    from .dataset_prepare import LABELS, ROOT
else:
    from dataset_prepare import LABELS, ROOT

CLASSES = sorted(LABELS)
CASCADE = Path(__file__).with_name("haarcascade_frontalface_default.xml")
WEIGHTS = ROOT / "model.weights.h5"


def build_model():
    from tensorflow import keras
    from tensorflow.keras import layers

    return keras.Sequential([
        keras.Input(shape=(48, 48, 1)),
        layers.Conv2D(32, 3, activation="relu"),
        layers.Conv2D(64, 3, activation="relu"),
        layers.MaxPooling2D(),
        layers.Dropout(0.25),
        layers.Conv2D(128, 3, activation="relu"),
        layers.MaxPooling2D(),
        layers.Conv2D(128, 3, activation="relu"),
        layers.MaxPooling2D(),
        layers.Dropout(0.25),
        layers.Flatten(),
        layers.Dense(1024, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(len(CLASSES), activation="softmax"),
    ])


def plot_history(history, output):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(12, 4), constrained_layout=True)
    for ax, metric in zip(fig.subplots(1, 2), ("accuracy", "loss")):
        epochs = range(1, len(history[metric]) + 1)
        ax.plot(epochs, history[metric], label="Train")
        ax.plot(epochs, history["val_" + metric], label="Validation")
        ax.set(xlabel="Epoch", ylabel=metric.capitalize())
        ax.legend()
    fig.savefig(output)


def train(data, weights, epochs):
    for group in ("train", "test"):
        for label in CLASSES:
            if not (data / group / label).is_dir():
                raise ValueError(f"Missing {data / group / label}. Run dataset_prepare.py first.")
    from tensorflow import keras

    def images(split):
        dataset = keras.utils.image_dataset_from_directory(
            str(data / split), class_names=CLASSES, label_mode="categorical",
            color_mode="grayscale", image_size=(48, 48), batch_size=64,
            shuffle=split == "train", seed=42,
        )
        return dataset.map(lambda x, y: (x / 255.0, y))

    model = build_model()
    schedule = keras.optimizers.schedules.InverseTimeDecay(1e-4, 1, 1e-6)
    model.compile(loss="categorical_crossentropy",
                  optimizer=keras.optimizers.Adam(learning_rate=schedule),
                  metrics=["accuracy"])
    result = model.fit(images("train"), validation_data=images("test"), epochs=epochs)
    weights.parent.mkdir(parents=True, exist_ok=True)
    model.save_weights(str(weights))
    plot_history(result.history, weights.with_name("plot.png"))


def face_batch(gray):
    import cv2
    pixels = cv2.resize(gray, (48, 48)).astype(np.float32) / 255.0
    return pixels[None, :, :, None]


def display(weights, camera):
    if not weights.is_file():
        raise FileNotFoundError(f"Missing {weights}. Train first or pass --weights.")
    import cv2

    detector = cv2.CascadeClassifier(str(CASCADE))
    if detector.empty():
        raise OSError(f"Could not load {CASCADE}")
    model = build_model()
    model.load_weights(str(weights))
    cap = cv2.VideoCapture(camera)
    try:
        if not cap.isOpened():
            raise OSError(f"Could not open camera {camera}")
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                raise OSError("Camera stopped returning frames.")
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            for x, y, w, h in detector.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5):
                batch = face_batch(gray[y:y + h, x:x + w])
                prediction = model(batch, training=False)
                label = CLASSES[int(np.argmax(prediction[0]))].capitalize()
                cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
                cv2.putText(frame, label, (x, max(24, y - 6)), cv2.FONT_HERSHEY_SIMPLEX,
                            0.8, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.imshow("Expressions", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("train", "display"), required=True)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--camera", type=int, default=0)
    args = parser.parse_args()
    weights = args.weights or WEIGHTS
    try:
        if args.mode == "train":
            if args.epochs < 1 or not weights.name.endswith(".weights.h5"):
                parser.error("Use positive --epochs and a filename ending in .weights.h5.")
            train(args.data, weights, args.epochs)
        else:
            if args.weights is None and not weights.exists() and (ROOT / "model.h5").exists():
                weights = ROOT / "model.h5"
            display(weights, args.camera)
    except (OSError, ValueError, ImportError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
