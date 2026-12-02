"""Evaluate the saved FlowerVision model on the original held-out test split.

Run from the project root with the project virtual environment activated:
    python src/evaluate_model.py

The script verifies the downloaded test-index manifest against the notebook's
seeded stratified split before running inference. It never trains or modifies
the saved model.
"""

from __future__ import annotations

import hashlib
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "flower_model.keras"
SPLIT_PATH = ROOT / "data" / "original_test_split.npz"
INDEX_PATH = ROOT / "data" / "original_test_idx.npy"
TFDS_DATA_DIR = ROOT / "data" / "_tfds_eval"
SCREENSHOTS_DIR = ROOT / "screenshots"
REPORT_PATH = ROOT / "evaluation_report.md"

SEED = 42
EXPECTED_TFDS_VERSION = "3.0.1"
CLASS_NAMES = ["Daisy", "Dandelion", "Roses", "Sunflowers", "Tulips"]
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def make_dataset(images: list[np.ndarray], labels: np.ndarray) -> tf.data.Dataset:
    """Mirror the notebook's non-augmented test preprocessing and batching."""
    dataset = tf.data.Dataset.from_generator(
        lambda: ((image, int(label)) for image, label in zip(images, labels)),
        output_signature=(
            tf.TensorSpec(shape=(None, None, 3), dtype=tf.uint8),
            tf.TensorSpec(shape=(), dtype=tf.int32),
        ),
    )
    dataset = dataset.map(
        lambda image, label: (
            tf.image.resize(image, IMAGE_SIZE),
            tf.cast(label, tf.int32),
        ),
        num_parallel_calls=tf.data.AUTOTUNE,
    )
    dataset = dataset.cache().batch(BATCH_SIZE)
    batch_count = (len(labels) + BATCH_SIZE - 1) // BATCH_SIZE
    dataset = dataset.apply(tf.data.experimental.assert_cardinality(batch_count))
    return dataset.prefetch(tf.data.AUTOTUNE)


def save_confusion_matrix(cm: np.ndarray) -> Path:
    SCREENSHOTS_DIR.mkdir(parents=True, exist_ok=True)
    output = SCREENSHOTS_DIR / "confusion_matrix.png"
    fig, ax = plt.subplots(figsize=(8, 7))
    image = ax.imshow(cm, cmap="Blues")
    ax.set_title("FlowerVision AI — Held-out Test Confusion Matrix")
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("Actual class")
    ax.set_xticks(range(len(CLASS_NAMES)), CLASS_NAMES, rotation=35, ha="right")
    ax.set_yticks(range(len(CLASS_NAMES)), CLASS_NAMES)
    threshold = cm.max() / 2 if cm.size else 0
    for row in range(cm.shape[0]):
        for col in range(cm.shape[1]):
            ax.text(
                col,
                row,
                str(cm[row, col]),
                ha="center",
                va="center",
                color="white" if cm[row, col] > threshold else "black",
            )
    fig.colorbar(image, ax=ax, label="Image count")
    fig.tight_layout()
    fig.savefig(output, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return output


def save_sample_predictions(
    images: list[np.ndarray],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probabilities: np.ndarray,
) -> Path:
    SCREENSHOTS_DIR.mkdir(parents=True, exist_ok=True)
    output = SCREENSHOTS_DIR / "sample_predictions.png"
    sample_count = min(10, len(y_true))
    selected = np.random.default_rng(SEED).choice(
        len(y_true), size=sample_count, replace=False
    )
    rows = int(np.ceil(sample_count / 5))
    fig, axes = plt.subplots(rows, 5, figsize=(17, 4.2 * rows), squeeze=False)
    for ax, index in zip(axes.flat, selected):
        ax.imshow(images[index])
        actual = CLASS_NAMES[int(y_true[index])]
        predicted = CLASS_NAMES[int(y_pred[index])]
        confidence = float(probabilities[index, y_pred[index]])
        ax.set_title(
            f"Actual: {actual}\nPredicted: {predicted}\nConfidence: {confidence:.1%}",
            color="darkgreen" if actual == predicted else "darkred",
            fontsize=9,
        )
        ax.axis("off")
    for ax in axes.flat[sample_count:]:
        ax.axis("off")
    fig.suptitle("Held-out Test Examples", fontsize=14)
    fig.tight_layout()
    fig.savefig(output, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return output


def render_report(
    *,
    evaluated_at: str,
    tf_version: str,
    tfds_version: str,
    sklearn_version: str,
    dataset_version: str,
    counts: np.ndarray,
    test_loss: float,
    test_accuracy: float,
    report: dict,
    cm: np.ndarray,
    model_digest: str,
    model_bytes: int,
) -> str:
    per_class = "\n".join(
        f"| {name} | {report[name]['precision']:.4f} | "
        f"{report[name]['recall']:.4f} | {report[name]['f1-score']:.4f} | "
        f"{int(report[name]['support'])} |"
        for name in CLASS_NAMES
    )
    cm_rows = "\n".join(
        f"| {CLASS_NAMES[row]} | " + " | ".join(str(int(value)) for value in cm[row]) + " |"
        for row in range(len(CLASS_NAMES))
    )
    macro = report["macro avg"]
    weighted = report["weighted avg"]
    return f"""# FlowerVision AI — Evaluation Report

## Evaluation provenance

- Evaluation date: {evaluated_at} (Asia/Kolkata)
- Model file: `models/flower_model.keras`
- Model size: {model_bytes:,} bytes
- Model SHA-256: `{model_digest}`
- TensorFlow: {tf_version}
- TensorFlow Datasets: {tfds_version}
- scikit-learn: {sklearn_version}
- Dataset: TensorFlow Datasets `tf_flowers`, version {dataset_version}
- Original test indices: `data/original_test_split.npz` (`test_idx` and `y_test`)
- Split verification: saved indices and labels matched the notebook's seed-42 stratified split against the same TFDS release.

## Dataset and preprocessing

The held-out test set contains **{int(counts.sum())} images**. Class order is Daisy, Dandelion, Roses, Sunflowers, Tulips. Test support by class: {', '.join(f'{name} {int(count)}' for name, count in zip(CLASS_NAMES, counts))}.

The notebook loads TFDS with `shuffle_files=False`, maps TFDS labels to the class order above, and applies a stratified 70/15/15 index split with `random_state=42`. Test images are resized to 224×224 with `tf.image.resize`, batched at 32, and are not augmented. The saved model applies RGB rescaling `x / 127.5 - 1`, matching MobileNetV2 preprocessing. The test data is not used for training, early stopping, or checkpoint selection.

## Model architecture

ImageNet-initialized MobileNetV2 (`include_top=False`, frozen base), GlobalAveragePooling2D, Dropout(0.25), and a five-class Dense softmax layer. The model accepts 224×224 RGB input. The saved artifact was loaded for inference; this evaluation did not train or modify it.

## Overall test results

- Test loss (sparse categorical cross-entropy): **{test_loss:.4f}**
- Test accuracy: **{test_accuracy:.4f}** ({test_accuracy:.2%})
- Macro precision: **{macro['precision']:.4f}**
- Macro recall: **{macro['recall']:.4f}**
- Macro F1-score: **{macro['f1-score']:.4f}**
- Weighted precision: **{weighted['precision']:.4f}**
- Weighted recall: **{weighted['recall']:.4f}**
- Weighted F1-score: **{weighted['f1-score']:.4f}**

## Per-class results

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
{per_class}

## Confusion matrix

Rows are actual labels and columns are predictions, in class order Daisy, Dandelion, Roses, Sunflowers, Tulips.

| Actual \\ Predicted | {' | '.join(CLASS_NAMES)} |
|---|---:|---:|---:|---:|---:|
{cm_rows}

![Confusion matrix](screenshots/confusion_matrix.png)

## Sample predictions

![Held-out test sample predictions with confidence](screenshots/sample_predictions.png)

Confidence values shown for these examples are per-image softmax scores; they are not model accuracy or calibrated probabilities.

## Limitations

- Results describe this single held-out split of the small TF Flowers dataset and do not establish performance on flowers photographed in other settings.
- The split is stratified by image label; no duplicate-image or photographer/group split audit was performed.
- Softmax confidence is not calibrated uncertainty.
- These metrics are valid only for the recorded model file, dataset release, saved test indices, and preprocessing described above.
"""


def main() -> None:
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Trained model not found: {MODEL_PATH}")
    if not SPLIT_PATH.is_file():
        raise FileNotFoundError(
            f"Original test split manifest not found: {SPLIT_PATH}. "
            "Evaluation stopped to avoid substituting a new test split."
        )

    with np.load(SPLIT_PATH, allow_pickle=False) as split:
        test_indices = np.asarray(split["test_idx"], dtype=np.int64)
        y_test_saved = np.asarray(split["y_test"], dtype=np.int32)
    if INDEX_PATH.is_file():
        separate_indices = np.load(INDEX_PATH, allow_pickle=False)
        if not np.array_equal(test_indices, separate_indices):
            raise ValueError("The .npy and .npz test-index files disagree.")
    if len(test_indices) != len(y_test_saved) or len(np.unique(test_indices)) != len(test_indices):
        raise ValueError("Test manifest has inconsistent lengths or duplicate indices.")

    builder = tfds.builder("tf_flowers", data_dir=str(TFDS_DATA_DIR))
    dataset_version = str(builder.version)
    if dataset_version != EXPECTED_TFDS_VERSION:
        raise RuntimeError(
            f"Expected TFDS dataset version {EXPECTED_TFDS_VERSION}, got {dataset_version}. "
            "Evaluation stopped rather than silently using another dataset release."
        )
    dataset, info = tfds.load(
        "tf_flowers",
        split="train",
        as_supervised=True,
        with_info=True,
        shuffle_files=False,
        data_dir=str(TFDS_DATA_DIR),
    )
    label_lookup = {name: index for index, name in enumerate(info.features["label"].names)}
    label_to_output = {
        label_lookup["daisy"]: 0,
        label_lookup["dandelion"]: 1,
        label_lookup["roses"]: 2,
        label_lookup["sunflowers"]: 3,
        label_lookup["tulips"]: 4,
    }
    dataset_size = int(info.splits["train"].num_examples)
    all_labels = np.empty(dataset_size, dtype=np.int32)
    test_position = {int(index): position for position, index in enumerate(test_indices)}
    test_images: list[np.ndarray | None] = [None] * len(test_indices)
    reconstructed_test_labels = np.empty(len(test_indices), dtype=np.int32)

    for index, (image, tfds_label) in enumerate(tfds.as_numpy(dataset)):
        mapped_label = label_to_output[int(tfds_label)]
        all_labels[index] = mapped_label
        position = test_position.get(index)
        if position is not None:
            test_images[position] = image
            reconstructed_test_labels[position] = mapped_label

    if np.any(test_indices < 0) or np.any(test_indices >= dataset_size):
        raise ValueError("A saved test index lies outside the dataset.")
    if any(image is None for image in test_images):
        raise RuntimeError("Failed to reconstruct every saved test image.")
    if not np.array_equal(reconstructed_test_labels, y_test_saved):
        raise ValueError("Saved test labels do not match TFDS labels at saved indices.")

    # Re-run the exact split expression and require exact test-index order match.
    indices = np.arange(dataset_size)
    train_val_indices, candidate_test_indices = train_test_split(
        indices, test_size=0.15, random_state=SEED, stratify=all_labels
    )
    train_test_split(
        train_val_indices,
        test_size=(0.15 / 0.85),
        random_state=SEED,
        stratify=all_labels[train_val_indices],
    )
    if not np.array_equal(candidate_test_indices, test_indices):
        raise ValueError(
            "Saved test indices do not match the notebook's seed-42 split in this environment."
        )

    y_true = y_test_saved
    test_ds = make_dataset([image for image in test_images if image is not None], y_true)

    model = tf.keras.models.load_model(MODEL_PATH)
    if tuple(model.input_shape[1:]) != (224, 224, 3):
        raise ValueError(f"Unexpected model input shape: {model.input_shape}")
    if int(model.output_shape[-1]) != len(CLASS_NAMES):
        raise ValueError(f"Expected five outputs, got {model.output_shape}")

    evaluation = model.evaluate(test_ds, verbose=1, return_dict=True)
    probabilities = np.asarray(model.predict(test_ds, verbose=1))
    if probabilities.shape != (len(y_true), len(CLASS_NAMES)):
        raise ValueError(f"Unexpected prediction matrix shape: {probabilities.shape}")
    if not np.all(np.isfinite(probabilities)) or not np.allclose(
        probabilities.sum(axis=1), 1.0, rtol=1e-4, atol=1e-4
    ):
        raise ValueError("Model output is not a finite five-class probability distribution.")

    y_pred = np.argmax(probabilities, axis=1)
    accuracy = float(accuracy_score(y_true, y_pred))
    test_loss = float(evaluation["loss"])
    report = classification_report(
        y_true,
        y_pred,
        labels=np.arange(len(CLASS_NAMES)),
        target_names=CLASS_NAMES,
        zero_division=0,
        output_dict=True,
    )
    cm = confusion_matrix(y_true, y_pred, labels=np.arange(len(CLASS_NAMES)))
    counts = np.bincount(y_true, minlength=len(CLASS_NAMES))

    cm_path = save_confusion_matrix(cm)
    sample_path = save_sample_predictions(
        [image for image in test_images if image is not None], y_true, y_pred, probabilities
    )
    evaluated_at = datetime.now(ZoneInfo("Asia/Kolkata")).strftime("%Y-%m-%d %H:%M %Z")
    report_text = render_report(
        evaluated_at=evaluated_at,
        tf_version=tf.__version__,
        tfds_version=tfds.__version__,
        sklearn_version=__import__("sklearn").__version__,
        dataset_version=dataset_version,
        counts=counts,
        test_loss=test_loss,
        test_accuracy=accuracy,
        report=report,
        cm=cm,
        model_digest=sha256(MODEL_PATH),
        model_bytes=MODEL_PATH.stat().st_size,
    )
    REPORT_PATH.write_text(report_text, encoding="utf-8")

    print(f"Verified test images: {len(y_true)}")
    print("Class counts:", dict(zip(CLASS_NAMES, counts.tolist())))
    print(f"Test loss: {test_loss:.6f}")
    print(f"Test accuracy: {accuracy:.6f}")
    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES, zero_division=0))
    print("Confusion matrix:\n", cm)
    print("Saved:", REPORT_PATH)
    print("Saved:", cm_path)
    print("Saved:", sample_path)


if __name__ == "__main__":
    main()
