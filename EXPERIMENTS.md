# Experiments

Run the commands from the repository root. Paths inside `configs/geosc.json` are
relative to the config file. Seed 13 and undocumented numerical settings are current
implementation defaults. Preserve the original run configuration when reproducing paper values.

## Network and pseudo-mask comparisons

```sh
python main_geosc.py list
python main_geosc.py run --config configs/geosc.json --cases architecture --seeds 13
python main_geosc.py features --config configs/geosc.json --split test
python main_geosc.py run --config configs/geosc.json --cases direct --seeds 13 --stages predict,evaluate
```

The architecture group covers Table 3. It includes plain U-Net and DecoderFPN comparisons
with K-means, spectral partitioning and fused masks, along with the three U-Net module
comparisons. SegFormer and Mask2Former can be selected with `--cases segformer mask2former`
after configuring their model folders. The Mask2Former learner uses a binary semantic
adaptation.

### U-Net modules with K-means pseudo-masks

```sh
python main_geosc.py run --config configs/geosc.json --cases unet_modules --seeds 13
```

For a given seed, all four cases use the same K-means pseudo-mask cache and common
training configuration. The three module variants use the standard U-Net decoder and
each adds one module. DecoderFPN is evaluated in its own case.

| Case | Variant | Module placement |
|---|---|---|
| `kmeans_unet` | U-Net | Standard encoder, decoder and skip connections |
| `kmeans_aspp` | U-Net + ASPP | After the bottleneck and before upsampling |
| `kmeans_cbam` | U-Net + CBAM | On the final decoder feature before the output head |
| `kmeans_ag` | U-Net + AG | At each of the four skip connections before concatenation |

Section 3.3.1 specifies the module and pseudo-mask source. Module placement follows
the released implementation choices above. The original test split and run artifacts
are required to verify the values reported in Table 3.

## DPMF and RSPS ablations

```sh
python -m geosc_fiber.experiments.fair_experiments prepare --config configs/geosc.json --out-dir outputs/study --seeds 13
python -m geosc_fiber.experiments.fair_experiments run --plan outputs/study/plan.json --section core
python -m geosc_fiber.experiments.fair_experiments run --plan outputs/study/plan.json --section fusion
python -m geosc_fiber.experiments.fair_experiments run --plan outputs/study/plan.json --section loss
python -m geosc_fiber.experiments.fair_experiments run --plan outputs/study/plan.json --section direct
python -m geosc_fiber.experiments.fair_experiments report --plan outputs/study/plan.json
```

Extract train features first. The fusion group derives no-neighborhood,
fixed-patch and consensus-only settings. The loss group derives coarse BCE–Dice,
hard seeds only and graph seed propagation. The `direct` section extracts test
features itself for direct pseudo-mask evaluation. Each group uses the same held-out
test images and saves its own outputs. Segmentation metrics are computed per image
before averaging. Reported fractions can be multiplied by 100 for manuscript tables.

## External baselines

Set the upstream repository, checkpoint/config and interpreter for each method in
`external`. Repositories for [CutLER](https://github.com/facebookresearch/CutLER),
[CuVLER and VoteCut](https://github.com/shahaf-arica/CuVLER),
[STEGO](https://github.com/mhamilton723/STEGO),
[U2Seg](https://github.com/u2seg/U2Seg), and
[UnSAM](https://github.com/frank-xwang/UnSAM) are installed separately.
Set VoteCut's local encoder paths in its `vote_models` JSON.
Use a `models` list of objects with `name`, `repo` and `checkpoint` fields.
The full comparison expects `dino_s16`, `dinov2_b14`, `dinov2_s14`, `dino_b16`,
`dino_s8` and `dino_b8`. Paths inside this JSON are relative to that file.
STEGO and U2Seg fit binary foreground mapping using unlabeled training images.

```sh
python -m geosc_fiber.experiments.fair_experiments run --plan outputs/study/plan.json --section transfer
python -m geosc_fiber.experiments.fair_experiments run --plan outputs/study/plan.json --section shared
```

The shared arm runs after the complete core arm. It trains the same decoder with
VoteCut pseudo-masks. The transfer arm also includes direct VoteCut inference.

## Geometry

For the end-to-end workflow, provide raw images grouped by category and a scale CSV
with `relative_image_path,um_per_px`. Verify these calibrations before confirming them.

```sh
python -m geosc_fiber.measurement.measure_run --config configs/geosc.json --images-root data/measurement_images --scales-csv data/scales.csv --confirm-scale --out-dir outputs/measurement
```

If native-resolution binary masks already exist, use the schema in
`data/geometry_manifest.example.csv` and run

```sh
python -m geosc_fiber.geometry.paper_measurement --manifest data/geometry_manifest.csv --out-dir outputs/geometry --confirm-scale
```

Set `--bottom-start` from the native image's instrument footer, or use 0 to disable
footer removal. The estimator records width profiles and crimp ratio as endpoint
distance divided by visible centerline length. The category reports are based on
available measurement images. The original 60-image set and measurement records are
required for exact comparison to the historical manuscript tables.

