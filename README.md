# FlowerVision AI

FlowerVision AI is a beginner-friendly image classification project that predicts one of five flower categories from a photo: Daisy, Dandelion, Roses, Sunflowers, or Tulips. It uses TensorFlow/Keras transfer learning with an ImageNet-pretrained MobileNetV2 and provides a Streamlit interface for inference.

## Problem statement

Classify an input flower photograph into one of five labels. The project demonstrates dataset exploration, reproducible data splitting, training-only augmentation, transfer learning, held-out evaluation, and a small deployment app.

## Features

- Colab-ready training and evaluation notebook
- Stratified 70/15/15 train, validation, and test partitions
- MobileNetV2 preprocessing embedded in the exported model
- Validation-based early stopping, best-model checkpointing, and learning-rate reduction
- Test-set accuracy, loss, per-class precision/recall/F1, and confusion matrix
- Streamlit upload flow with class probabilities and helpful missing-model feedback

## Technologies

Python, TensorFlow/Keras, TensorFlow Datasets, MobileNetV2, NumPy, Matplotlib, scikit-learn, Pillow, and Streamlit.

## Dataset

The notebook loads `tf_flowers` from [TensorFlow Datasets](https://www.tensorflow.org/datasets/catalog/tf_flowers). It is a small, imbalanced educational image dataset. Its five categories do not represent the full variety of flowers or real-world image conditions, so evaluation on this dataset does not guarantee reliable predictions for arbitrary photos. Consult the TFDS catalog and the dataset's cited source for license and attribution details before redistributing image data. The dataset is downloaded at training time and is not stored in this repository.

## Model architecture

RGB 224?224 images pass through a serializable Keras rescaling layer that implements MobileNetV2 preprocessing (`x / 127.5 - 1`), training-only random augmentation, a frozen ImageNet-initialized MobileNetV2 feature extractor, GlobalAveragePooling2D, Dropout, and a five-class softmax Dense layer. Fine-tuning is not performed.

## Project structure

```text
FlowerVision-AI/
??? app/app.py
??? data/
?   ??? original_test_idx.npy
?   ??? original_test_split.npz
??? evaluation_report.md
??? models/
?   ??? flower_model.keras
?   ??? flower_model_best.keras
??? notebooks/flower_classification.ipynb
??? screenshots/
?   ??? confusion_matrix.png
?   ??? sample_predictions.png
??? src/evaluate_model.py
??? .gitignore
??? LICENSE
??? README.md
??? requirements.txt
```

The small split manifests preserve the original held-out test indices and labels. The downloaded TFDS cache is kept under `data/_tfds_eval/` and ignored by Git. Trained `.keras` files are also ignored because of their size.

## Installation (Windows / VS Code)

Open a PowerShell terminal in the project directory:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, use the current terminal session's policy adjustment or activate from Command Prompt with `.venv\Scripts\activate.bat`. TensorFlow installation availability depends on your Python version and operating system; the notebook is intended to be trained in Google Colab.

## Train in Google Colab

1. Upload or open `notebooks/flower_classification.ipynb` in Google Colab.
2. Choose **Runtime → Change runtime type** and select a GPU if available (CPU is also supported).
3. Run the notebook setup cell to install `importlib_resources`, a dependency missing from some fresh Colab runtimes. If needed, install the other libraries with `%pip install tensorflow-datasets scikit-learn matplotlib`.
4. Run all cells from top to bottom. TFDS downloads the dataset; MobileNetV2 may download ImageNet weights.
5. Review the generated plots and actual test metrics. The notebook does not contain pre-filled or fabricated results.

## Download and place the trained model

The final notebook cell offers a Colab download of `flower_model.keras`. Save that file locally in this project's `models` directory so the final path is:

```text
models/flower_model.keras
```

The notebook also saves the best validation checkpoint during training. The final exported file is the best checkpoint restored by early stopping. Model files are excluded from Git because they can be large; keep a separate backup if needed.

## Run the Streamlit application

From the activated project environment, in the project root:

```powershell
python -m streamlit run app/app.py
```

Upload a JPG, JPEG, or PNG image. Until `models/flower_model.keras` is present, the app explains how to add the trained model. The app resizes RGB pixels to 224×224 and passes values in `[0,255]`; the model applies the same MobileNetV2 preprocessing used during training.

## Verified evaluation results

The saved model was evaluated on the original 551-image held-out test split. The split manifest was checked against the notebook's seed-42 stratified split using TFDS `tf_flowers` version 3.0.1. The test set was used for evaluation only, not training or checkpoint selection.

| Metric | Result |
|---|---:|
| Test accuracy | **90.74%** |
| Test loss (sparse categorical cross-entropy) | **0.2696** |
| Macro precision | **0.9053** |
| Macro recall | **0.9082** |
| Macro F1-score | **0.9063** |
| Weighted precision | **0.9085** |
| Weighted recall | **0.9074** |
| Weighted F1-score | **0.9075** |

| Class | Precision | Recall | F1-score | Test images |
|---|---:|---:|---:|---:|
| Daisy | 0.8824 | 0.9474 | 0.9137 | 95 |
| Dandelion | 0.9545 | 0.9333 | 0.9438 | 135 |
| Roses | 0.8600 | 0.8958 | 0.8776 | 96 |
| Sunflowers | 0.9505 | 0.9143 | 0.9320 | 105 |
| Tulips | 0.8793 | 0.8500 | 0.8644 | 120 |

The complete evaluation date, model hash, confusion matrix, per-class report, and limitations are recorded in [evaluation_report.md](evaluation_report.md). Re-run the evaluation with the original split manifest using:

```powershell
python src/evaluate_model.py
```

The evaluation script verifies the test indices and labels against the notebook split before inference. It never trains or modifies the saved model.

## Screenshots

Confusion matrix for the held-out test set:

![FlowerVision test confusion matrix](screenshots/confusion_matrix.png)

Sample held-out predictions with actual labels, predicted labels, and confidence:

![FlowerVision held-out sample predictions](screenshots/sample_predictions.png)

## Future improvements

- Compare optional fine-tuning of the final MobileNetV2 layers using validation data.
- Add confidence calibration and a clear low-confidence response.
- Evaluate on additional independently collected images and broader conditions.
- Add automated tests for input validation and model output handling.

## License

The project code is provided under the MIT License. Dataset images are external and remain subject to their own source terms; see the dataset catalog before reuse.
