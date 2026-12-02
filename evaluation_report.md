# FlowerVision AI — Evaluation Report

## Evaluation provenance

- Evaluation date: 2026-12-01 22:06 IST (Asia/Kolkata)
- Model file: `models/flower_model.keras`
- Model size: 9,710,631 bytes
- Model SHA-256: `03075a16e8deb1335419782bed5e8bae7149f5d13f8bed6f3a295a5e32825b08`
- TensorFlow: 2.22.0
- TensorFlow Datasets: 4.9.10
- scikit-learn: 1.9.1
- Dataset: TensorFlow Datasets `tf_flowers`, version 3.0.1
- Original test indices: `data/original_test_split.npz` (`test_idx` and `y_test`)
- Split verification: saved indices and labels matched the notebook's seed-42 stratified split against the same TFDS release.

## Dataset and preprocessing

The held-out test set contains **551 images**. Class order is Daisy, Dandelion, Roses, Sunflowers, Tulips. Test support by class: Daisy 95, Dandelion 135, Roses 96, Sunflowers 105, Tulips 120.

The notebook loads TFDS with `shuffle_files=False`, maps TFDS labels to the class order above, and applies a stratified 70/15/15 index split with `random_state=42`. Test images are resized to 224×224 with `tf.image.resize`, batched at 32, and are not augmented. The saved model applies RGB rescaling `x / 127.5 - 1`, matching MobileNetV2 preprocessing. The test data is not used for training, early stopping, or checkpoint selection.

## Model architecture

ImageNet-initialized MobileNetV2 (`include_top=False`, frozen base), GlobalAveragePooling2D, Dropout(0.25), and a five-class Dense softmax layer. The model accepts 224×224 RGB input. The saved artifact was loaded for inference; this evaluation did not train or modify it.

## Overall test results

- Test loss (sparse categorical cross-entropy): **0.2696**
- Test accuracy: **0.9074** (90.74%)
- Macro precision: **0.9053**
- Macro recall: **0.9082**
- Macro F1-score: **0.9063**
- Weighted precision: **0.9085**
- Weighted recall: **0.9074**
- Weighted F1-score: **0.9075**

## Per-class results

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Daisy | 0.8824 | 0.9474 | 0.9137 | 95 |
| Dandelion | 0.9545 | 0.9333 | 0.9438 | 135 |
| Roses | 0.8600 | 0.8958 | 0.8776 | 96 |
| Sunflowers | 0.9505 | 0.9143 | 0.9320 | 105 |
| Tulips | 0.8793 | 0.8500 | 0.8644 | 120 |

## Confusion matrix

Rows are actual labels and columns are predictions, in class order Daisy, Dandelion, Roses, Sunflowers, Tulips.

| Actual \ Predicted | Daisy | Dandelion | Roses | Sunflowers | Tulips |
|---|---:|---:|---:|---:|---:|
| Daisy | 90 | 2 | 1 | 0 | 2 |
| Dandelion | 5 | 126 | 0 | 2 | 2 |
| Roses | 3 | 0 | 86 | 0 | 7 |
| Sunflowers | 3 | 3 | 0 | 96 | 3 |
| Tulips | 1 | 1 | 13 | 3 | 102 |

![Confusion matrix](screenshots/confusion_matrix.png)

## Sample predictions

![Held-out test sample predictions with confidence](screenshots/sample_predictions.png)

Confidence values shown for these examples are per-image softmax scores; they are not model accuracy or calibrated probabilities.

## Limitations

- Results describe this single held-out split of the small TF Flowers dataset and do not establish performance on flowers photographed in other settings.
- The split is stratified by image label; no duplicate-image or photographer/group split audit was performed.
- Softmax confidence is not calibrated uncertainty.
- These metrics are valid only for the recorded model file, dataset release, saved test indices, and preprocessing described above.
