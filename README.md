# Image Segmentation

Semantic segmentation of **person, car, chair and clock** (plus background) on a mixed ADE20K + COCO dataset. The whole pipeline runs in a single Google Colab notebook: data preparation, exploratory analysis, model training and ablations, and final evaluation.

## Task

Each pixel is classified into one of five classes:

| Label | Class |
|-------|-------|
| 0 | background |
| 1 | person |
| 2 | car |
| 3 | chair |
| 4 | clock |

All other categories in the source annotations are collapsed into background. Crowd regions (`iscrowd=1`) are handled with an ignore label (255) so they don't distort the loss.

## Dataset

The notebook uses `RMDS_segmentation_dataset_semA_2026.zip`, a COCO-format dataset mixing ADE20K and COCO images.

**The dataset is not included in this repository.** Upload the zip when the notebook asks for it in Colab, or place it next to the notebook (or set the `SEG_ZIP` environment variable) when running locally.

## Repository contents

| File | Description |
|------|-------------|
| `segmentation_assignment_colab.ipynb` | The full notebook (Part 1 and Part 2) |
| `README.md` | This file |

## What the notebook does

### Part 1: Preprocessing and EDA
1. Setup and dataset unpacking
2. Data-quality checks (image sizes and modes)
3. Converting COCO polygon/RLE annotations into semantic masks, with a sanity check against each annotation's `area`
4. Stratified train / validation / test split (stratified by the rarest class in each image)
5. Exploratory analysis: category counts, class balance (instances, images, pixels), object sizes, co-occurrence, split consistency, and visual mask checks
6. Class weights for the loss
7. Saving processed outputs

### Part 2: Training, ablations and evaluation
1. Setup and data loading with augmentation
2. Models: U-Net, U-Net++, FPN and DeepLabV3+ (via `segmentation_models_pytorch`), plus SegFormer-B0 and B2 initialised from ADE20K weights (via `transformers`)
3. Losses and metrics
4. Training loop
5. Experiments and ablations, with result plots
6. Zero-shot baselines: ADE20K-pretrained SegFormer-B0 and B2 with no fine-tuning
7. Final evaluation on the held-out test split (3 seeds per model, mean ± std)
8. Qualitative results and error analysis
9. Evaluation on 10 unseen AI-generated test images from a different source

## Getting started

### Google Colab (recommended)
1. Open `segmentation_assignment_colab.ipynb` in Colab (**File > Upload notebook**, or open it directly from GitHub).
2. Set the runtime to a GPU (**Runtime > Change runtime type**).
3. Run the cells in order and upload the dataset zip when prompted.

### Local
```bash
git clone https://github.com/srivinay916/image-segmentation.git
cd image-segmentation
pip install torch segmentation-models-pytorch transformers albumentations pycocotools pandas scikit-learn matplotlib pillow
export SEG_ZIP=/path/to/RMDS_segmentation_dataset_semA_2026.zip
jupyter notebook segmentation_assignment_colab.ipynb
```

A CUDA-capable GPU is strongly recommended for training.

## Requirements

- Python 3.10+
- PyTorch
- segmentation-models-pytorch
- transformers
- albumentations
- pycocotools
- numpy, pandas, scikit-learn, matplotlib, Pillow

The notebook installs any missing packages automatically when run in Colab.

## Results

Test-split results. Mean IoU is averaged over the four foreground classes (background excluded). Fine-tuned models are the best-validation checkpoint of each of 3 seeds, reported as mean ± std. Zero-shot models are a single evaluation with no training.

| Model | Seeds | Test mIoU | Person | Car | Chair | Clock |
|-------|:-----:|:---------:|:------:|:---:|:-----:|:-----:|
| **SegFormer-B2 fine-tuned (ADE init)** | 3 | **0.550 ± 0.013** | 0.784 ± 0.005 | 0.800 ± 0.015 | 0.421 ± 0.037 | 0.194 ± 0.082 |
| U-Net R34 (CE + Dice) | 3 | 0.435 ± 0.029 | 0.705 ± 0.016 | 0.586 ± 0.045 | 0.268 ± 0.026 | 0.183 ± 0.151 |
| DeepLabV3+ R34 (CE + Dice) | 3 | 0.428 ± 0.012 | 0.711 ± 0.007 | 0.546 ± 0.051 | 0.249 ± 0.014 | 0.205 ± 0.005 |
| SegFormer-B0 fine-tuned (ADE init) | 3 | 0.404 ± 0.015 | 0.718 ± 0.004 | 0.606 ± 0.069 | 0.293 ± 0.016 | 0.000 ± 0.000 |
| SegFormer-B2 zero-shot (ADE20K) | 1 | 0.542 | 0.772 | 0.794 | 0.445 | 0.158 |
| SegFormer-B0 zero-shot (ADE20K) | 1 | 0.487 | 0.698 | 0.730 | 0.337 | 0.184 |

Excluding clock, mean IoU over person, car and chair is 0.668 ± 0.017 for fine-tuned SegFormer-B2, 0.520 ± 0.012 for U-Net, 0.502 ± 0.014 for DeepLabV3+ and 0.539 ± 0.020 for SegFormer-B0.

### Key findings

- **SegFormer-B2 is the strongest model**, ahead of the ResNet-34 U-Net and DeepLabV3+ and of SegFormer-B0.
- **Pretrained ADE20K weights are already strong.** Zero-shot SegFormer-B2 (0.542) is close to the fine-tuned version (0.550), and zero-shot B0 (0.487) beats fine-tuned B0 (0.404) on test.
- **Clock is the weakest class** for every model, and results on it vary a lot between seeds. The fine-tuned SegFormer-B0 never predicts clock on the test split, giving an IoU of 0.
- **Person and car are easiest**; chair sits in between.

## Notes

- Clock is the hardest class: it has the fewest images and the smallest objects, so annotation quality limits the best achievable IoU, and clock scores are noisy.
- Seeds 42, 1 and 2 are used for the multi-seed results, so runs are reproducible up to GPU nondeterminism.

## Author

Sri Vinay Theeparti, University of Hertfordshire
