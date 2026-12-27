import argparse
import json
import random
from pathlib import Path

CLASS_NAMES = [
    "glioma_tumor",
    "meningioma_tumor",
    "no_tumor",
    "pituitary_tumor",
]
IMAGE_SIZE = 150
SEED = 101


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train the brain MRI classifier on the extracted dataset."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data"),
        help="Dataset directory containing Training/ and Testing/ (default: data).",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=Path("model/brain_tumor_model.keras"),
        help="Where to save the trained Keras model.",
    )
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=Path("artifacts"),
        help="Directory for training plots and evaluation report.",
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    return parser.parse_args()


def load_split(data_dir: Path, split: str):
    import cv2
    import numpy as np

    images = []
    labels = []

    for label_index, class_name in enumerate(CLASS_NAMES):
        class_dir = data_dir / split / class_name
        if not class_dir.is_dir():
            raise FileNotFoundError(
                f"Expected dataset folder was not found: {class_dir}"
            )

        for image_path in sorted(class_dir.iterdir()):
            if not image_path.is_file():
                continue
            image = cv2.imread(str(image_path))
            if image is None:
                print(f"Skipping unreadable image: {image_path}")
                continue
            images.append(cv2.resize(image, (IMAGE_SIZE, IMAGE_SIZE)))
            labels.append(label_index)

    if not images:
        raise ValueError(f"No readable images found in {data_dir / split}.")

    return np.asarray(images, dtype=np.uint8), np.asarray(labels, dtype=np.int64)


def build_model():
    import tensorflow as tf

    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(IMAGE_SIZE, IMAGE_SIZE, 3)),
            tf.keras.layers.Conv2D(32, (3, 3), activation="relu"),
            tf.keras.layers.Conv2D(64, (3, 3), activation="relu"),
            tf.keras.layers.MaxPooling2D((2, 2)),
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.Conv2D(64, (3, 3), activation="relu"),
            tf.keras.layers.Conv2D(64, (3, 3), activation="relu"),
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.MaxPooling2D((2, 2)),
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.Conv2D(128, (3, 3), activation="relu"),
            tf.keras.layers.Conv2D(128, (3, 3), activation="relu"),
            tf.keras.layers.Conv2D(128, (3, 3), activation="relu"),
            tf.keras.layers.MaxPooling2D((2, 2)),
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.Conv2D(128, (3, 3), activation="relu"),
            tf.keras.layers.Conv2D(256, (3, 3), activation="relu"),
            tf.keras.layers.MaxPooling2D((2, 2)),
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(512, activation="relu"),
            tf.keras.layers.Dense(512, activation="relu"),
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.Dense(len(CLASS_NAMES), activation="softmax"),
        ]
    )
    model.compile(
        loss="categorical_crossentropy",
        optimizer="Adam",
        metrics=["accuracy"],
    )
    return model


def save_training_plot(history, output_path: Path):
    import matplotlib.pyplot as plt

    epochs = range(1, len(history.history["accuracy"]) + 1)
    figure, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(epochs, history.history["accuracy"], label="Training")
    axes[0].plot(epochs, history.history["val_accuracy"], label="Validation")
    axes[0].set_title("Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()

    axes[1].plot(epochs, history.history["loss"], label="Training")
    axes[1].plot(epochs, history.history["val_loss"], label="Validation")
    axes[1].set_title("Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()

    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def main():
    args = parse_args()

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import tensorflow as tf
    from sklearn.metrics import classification_report, ConfusionMatrixDisplay

    if args.epochs < 1:
        raise ValueError("--epochs must be at least 1.")
    if args.batch_size < 1:
        raise ValueError("--batch-size must be at least 1.")

    random.seed(SEED)
    np.random.seed(SEED)
    tf.keras.utils.set_random_seed(SEED)

    train_images, train_labels = load_split(args.data_dir, "Training")
    test_images, test_labels = load_split(args.data_dir, "Testing")

    # Match the notebook's BGR pixel order and shuffle before validation_split.
    permutation = np.random.default_rng(SEED).permutation(len(train_images))
    train_images = train_images[permutation]
    train_labels = train_labels[permutation]
    train_targets = tf.keras.utils.to_categorical(
        train_labels, num_classes=len(CLASS_NAMES)
    )

    model = build_model()
    history = model.fit(
        train_images,
        train_targets,
        epochs=args.epochs,
        batch_size=args.batch_size,
        validation_split=0.1,
        shuffle=True,
    )

    args.model_path.parent.mkdir(parents=True, exist_ok=True)
    args.artifacts_dir.mkdir(parents=True, exist_ok=True)
    model.save(args.model_path)

    test_loss, test_accuracy = model.evaluate(
        test_images,
        tf.keras.utils.to_categorical(test_labels, num_classes=len(CLASS_NAMES)),
        batch_size=args.batch_size,
        verbose=0,
    )
    predictions = np.argmax(
        model.predict(test_images, batch_size=args.batch_size), axis=1
    )
    report = classification_report(
        test_labels,
        predictions,
        labels=range(len(CLASS_NAMES)),
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )
    report["test_loss"] = float(test_loss)
    report["test_accuracy"] = float(test_accuracy)

    report_path = args.artifacts_dir / "classification_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    save_training_plot(history, args.artifacts_dir / "training_history.png")
    figure, axis = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay.from_predictions(
        test_labels,
        predictions,
        labels=range(len(CLASS_NAMES)),
        display_labels=CLASS_NAMES,
        xticks_rotation=30,
        cmap="Blues",
        ax=axis,
    )
    figure.tight_layout()
    figure.savefig(args.artifacts_dir / "confusion_matrix.png", dpi=160)
    plt.close(figure)

    print(f"Saved model: {args.model_path}")
    print(f"Saved evaluation artifacts: {args.artifacts_dir}")
    print(f"Test accuracy: {test_accuracy:.4f}")


if __name__ == "__main__":
    main()
