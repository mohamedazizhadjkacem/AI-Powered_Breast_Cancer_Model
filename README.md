# Notebook: DataTXFF2.ipynb — Project README

This README documents everything performed in the notebook `DataTXFF2.ipynb` (located in this folder). It summarizes the purpose, dataset, preprocessing, model architecture, training and evaluation procedures, and instructions to reproduce the results locally or in Google Colab.

## 1. Project goal

Segment breast ultrasound images to detect regions of interest (tumor / lesion masks). The notebook implements an Attention U-Net for binary segmentation (mask prediction), trains it with data augmentation and balanced classes, evaluates pixel-wise and standard metrics, visualizes results, and saves the trained model.

## 2. Environment & main dependencies

- Python (3.7+ recommended)
- TensorFlow / Keras
- tf-explain (used for interpretability utilities)
- scikit-learn
- matplotlib
- numpy, pandas

Minimal pip requirements (as used or implied by the notebook):

```bash
pip install tensorflow keras tf-explain scikit-learn matplotlib numpy pandas
```

Note: The notebook installs `tf_explain` inside the notebook. When running locally, install packages in your environment first.

## 3. Dataset

- The notebook uses the BUSI dataset (Dataset_BUSI_with_GT) stored in Google Drive in the notebook. Example path used in the notebook:

  `/content/drive/MyDrive/BreastCancer_Project/1_Datasets/NvDataSet/archive/Dataset_BUSI_with_GT/`

- The dataset organization expected by the notebook: two folders `benign` and `malignant`. Each folder contains images and corresponding mask files where mask filenames include `_mask`.

Important: When running locally (Windows), update `data_dir` / image paths to your local path.

## 4. High-level steps done in the notebook

1. Setup and imports (TensorFlow, Keras, numpy, matplotlib, tf_explain, etc.).
2. Utility functions to load and display images and masks.
3. Build a balanced list of image paths and matching mask paths (undersampling the majority class).
4. Visualize images and masks (different colormaps and overlays).
5. Prepare arrays of images and masks using `load_images(...)` with a target `SIZE = 256`.
6. Compute class labels and class weights.
7. Apply data augmentation using `ImageDataGenerator` with a set of augmentation parameters.
8. Define custom layers and blocks: `EncoderBlock`, `DecoderBlock`, `AttentionGate` and then assemble an Attention U-Net model.
9. Compile the model with binary crossentropy and metrics: accuracy, MeanIoU (num_classes=2), Precision, Recall.
10. Create generators, split data (train/val/test), train the model with early stopping and augmentation.
11. Evaluate model on the test set using both Keras evaluate and a custom `evaluate_segmentation_performance` function (pixel-wise precision/recall/f1/iou/accuracy).
12. Visualize predictions and training curves.
13. Save the trained model to Google Drive (as .h5).

## 5. Important functions & components (what the notebook implements)

- load_image(image, SIZE): loads an image file, converts to array and resizes to (SIZE, SIZE), normalized to [0..1].
- load_images(image_paths, SIZE, mask=False, trim=None): batch loads multiple images; if mask=True returns single-channel masks.
- show_image(image, title=None, cmap=None, alpha=1) and show_mask(image, mask, cmap=None, alpha=0.4): utilities to display overlays.
- augment_data(images, masks, batch_size): yields augmented (image, mask) batches using ImageDataGenerator with consistent seeds.
- visualize_augmented_samples(images, masks, num_samples=5): convenience for plotting augmentation results.

Custom model components:
- EncoderBlock(Layer): two conv layers + dropout + optional pooling. Serialized with register_keras_serializable.
- DecoderBlock(Layer): upsampling + concatenation with skip connection followed by encoder-style convs.
- AttentionGate(Layer): attention mechanism over skip connections (conv, downsample, learn mask, upsample, multiply, optional batchnorm).

Model: Attention U-Net built from these blocks, final output conv layer with 1 filter and sigmoid activation.

Compilation:
- Loss: binary_crossentropy
- Optimizer: adam
- Metrics: accuracy, MeanIoU(num_classes=2, name='IoU'), Precision, Recall

## 6. Data augmentation parameters used

- rotation_range=15
- width_shift_range=0.1
- height_shift_range=0.1
- shear_range=0.1
- zoom_range=0.1
- horizontal_flip=True
- fill_mode='nearest'

Augmentation is applied with paired image and mask generators using the same seed so masks stay aligned.

## 7. Training setup and hyperparameters

- Image size: 256 x 256
- Batch size: 8
- Steps per epoch: computed from training set size (SPE = len(train_images) // BATCH_SIZE)
- Epochs: up to 60
- EarlyStopping: monitor='val_loss', patience=10, restore_best_weights=True

Generators:
- `train_generator()` yields paired image and mask batches (using ImageDataGenerator and the augmentation flow).
- `augmentation_generator = augment_data(train_images, train_masks, batch_size=BATCH_SIZE)` used in training pipeline.

Notes about reproducibility: random seeds set in some places (e.g., 42) for reproducibility of sampling/augmentation, but full determinism across TF runs may require additional seeds / environment control.

## 8. Evaluation

Two evaluation paths are used:

1. model.evaluate(test_images, test_masks): returns loss and compiled metrics (accuracy, IoU, precision, recall).
2. Custom function evaluate_segmentation_performance(model, test_images, test_masks, threshold=0.5) which computes pixel-wise:
   - precision
   - recall
   - f1_score
   - IoU
   - accuracy

This custom evaluator thresholds model outputs at 0.5 and counts TP/FP/TN/FN across all pixels in the test set.

## 9. Visualizations

- Random examples of image + true mask + predicted mask (thresholded at 0.5).
- Training curves plotted for loss, accuracy, IoU, precision, recall (training vs validation).
- Examples of augmented images & masks and multiple colormap overlays for inspection.

## 10. Model saving

- The notebook saves the trained model to Google Drive as an `.h5` file, e.g.: `/content/drive/MyDrive/BreastCancer_Project/3_Models/breast_cancer_segmentation_model3.h5`.

When running locally, adjust the path to a writable directory.

## 11. Reproduce locally (recommended steps)

1. Create a Python environment and install dependencies (see section 2).
2. Place the dataset on your machine and update `data_dir` (cells that mount Google Drive must be adjusted or removed).
3. Open `DataTXFF2.ipynb` in Jupyter / VS Code / Colab.
4. Run cells in order. Key cells you may need to edit:
   - Paths where the notebook mounts Google Drive or uses `/content/drive/...` (replace with `d:\path\to\Dataset_BUSI_with_GT` or similar on Windows).
   - If not using Google Colab, remove `drive.mount()` calls and `from google.colab import drive` imports.
5. If you have GPUs, ensure you install the GPU-enabled TensorFlow (and match CUDA/cuDNN versions).

Example: on Windows PowerShell, after activating your environment you can install dependencies:

```powershell
# from PowerShell
pip install tensorflow keras tf-explain scikit-learn matplotlib numpy pandas
```

Then open the notebook and run.

## 12. Contract / expected inputs & outputs (short)

- Inputs: folder containing `benign/` and `malignant/` images and corresponding mask files (mask filenames include `_mask`).
- Outputs: trained Attention U-Net model file (`.h5`), visualizations (matplotlib figures), printed evaluation metrics, and predictions for test images.
- Data shapes: images shaped to (SIZE, SIZE, 3) and masks (SIZE, SIZE, 1), with SIZE=256 in the notebook.

## 13. Edge cases & notes

- Missing or mismatched image/mask file pairs: the notebook attempts to pair by filename; mismatches will cause missing examples and should be checked.
- Large datasets / memory: the notebook loads all images into memory with `load_images(...)`. If dataset is large, switch to generator-based loading to avoid memory pressure.
- Class imbalance: the notebook undersamples the majority class to balance training; alternative strategies: oversampling, weighted loss, or focal loss.
- Device differences: training times and determinism vary between CPU/GPU and TF versions.

## 14. Next steps & suggested improvements

- Add explicit unit tests for data loaders (small sample files).
- Replace full in-memory dataset loading with a tf.data pipeline if dataset grows.
- Try dice loss or focal loss for improved segmentation handling of imbalance.
- Add model checkpointing during training to keep best model by validation IoU.
- Add a small inference script to load `.h5` model and run predictions on an arbitrary image folder.

## 15. Contact / provenance

This README was generated automatically by summarizing the contents of `DataTXFF2.ipynb`. If you need a version with additional details (full code blocks or a runnable script extracted from the notebook), I can add that as a separate `train.py` or `inference.py`.

---

Files in this folder:

- `DataTXFF2.ipynb` — original notebook described here.

If you want, I can also:
- extract the notebook into a modular Python package (data loading, model, train, evaluate scripts),
- produce a small `requirements.txt`, or
- add an inference script and a short test dataset and unit tests.

Please tell me which of those you'd like next.
