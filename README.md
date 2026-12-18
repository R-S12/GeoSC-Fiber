# GeoSC-Fiber

Code for **Geometry-Aware Self-Supervised Learning for Plant Fiber Geometric Measurement**.
GeoSC-Fiber learns fiber segmentation from unlabeled SEM images and uses the predicted masks
for scale-calibrated diameter and crimp ratio estimation.

## Installation

Use Python 3.10 or later and install PyTorch and torchvision for your hardware, then run

```sh
python -m pip install -r requirements.txt
```

The manuscript reports PyTorch 2.9.1 and CUDA 12.6. To run the Hugging Face segmentation
baselines, also install `requirements-transformers.txt`.

## Data and weights

Place raw train images, raw test images and manual test masks in separate directories.
See [data format](data/README.md) and [model setup](EXPERIMENTS.md#external-baselines).

```sh
python main_geosc.py prepare -- --train-images-root data/train_images --test-images-root data/test_images --annotations-root data/test_masks --annotation-kind mask --out-dir data/prepared
```

Obtain the [official DINOv2 repository](https://github.com/facebookresearch/dinov2)
and ViT-S/14 weights. Set their paths in `configs/geosc.json`. The final trained
GeoSC checkpoint, original image lists and manual references are supplied separately
by the authors when available.

## Quick start

```sh
python main_geosc.py features --config configs/geosc.json --split train
python main_geosc.py run --config configs/geosc.json --cases geosc --seeds 13
```

The second command runs pseudo-mask generation, supervision, training, inference and
evaluation. The checkpoint is selected using the training objective. Outputs include
native-resolution predictions and per-image segmentation scores.

To use an existing compatible checkpoint, supply an image manifest and checkpoint path.
Use `--split train` for unlabeled images and `--split test` for annotated images.

```sh
python -m geosc_fiber.segmentation.train predict --manifest data/prepared/split_manifest.csv --checkpoint outputs/full/results/geosc/seed_13/training/best.pt --out-dir outputs/predictions --split test
```

## Experiments and measurements

See [experiment commands](EXPERIMENTS.md) for architecture comparisons, pseudo-mask
ablations, external baselines, and geometric measurement. The architecture comparison
includes the three U-Net variants trained with K-means pseudo-masks in Section 3.3.1.
Reproducing the published values requires the original data and run settings.

## Code layout

| Module | Implementation |
|---|---|
| `main_geosc.py` | Common command-line entry |
| `geosc_fiber/features.py`, `partition.py`, `pseudo.py`, `fusion.py` | Frozen features and dual-branch pseudo-mask generation |
| `geosc_fiber/models.py` | U-Net, multiscale decoding and network variants |
| `geosc_fiber/refinement.py`, `losses.py` | Reliable seeds and partitioned supervision |
| `geosc_fiber/train.py`, `evaluation.py`, `metrics.py` | Training, prediction and evaluation |
| `geosc_fiber/geometry/`, `measure_run.py`, `measure_summary.py` | Diameter and crimp ratio |
| `geosc_fiber/experiments.py`, `fair_experiments.py` | Experiment selection and controlled comparisons |
| `configs/geosc.json` | Main configuration, with ablations derived by the experiment runner |

Please cite the manuscript by its title above. The spectral branch is this
project's graph construction and foreground selection implementation. External
repositories and weights retain their own license terms. The proposed code license
is included for author review.

See [manuscript geometry and paired Table 7 evaluation](MEASUREMENT.md) for the measurement study.
