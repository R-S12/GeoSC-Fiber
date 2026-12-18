# Geometric Measurement and Image-Level Evaluation

This document describes the scale-calibrated fiber diameter and crimp ratio measurements in GeoSC-Fiber and the image-level evaluation used in revised Table 7. All commands are run from the repository root. See [README.md](README.md) for installation and model training, and [EXPERIMENTS.md](EXPERIMENTS.md) for experimental configurations.

## 1. Measurement dataset and manual references

The measurement experiment uses 60 original SEM images from 12 plant fiber categories. GeoSC-Fiber and the six external baselines are evaluated on the same image set. Preserve the image identifiers, relative paths and verified category assignments so that manual and automated measurements can be paired by image.

Prepare a calibration CSV (for example, `data/scales.csv`) with the following fields:

| Field | Description |
|---|---|
| `relative_image_path` | Original SEM image path relative to the measurement image directory. |
| `um_per_px` | Verified isotropic pixel size in micrometres per pixel (μm/px), obtained from the original SEM scale bar or instrument calibration. |
| `bottom_start` | Row at which the instrument information footer begins, in original-image pixel coordinates. Set to `0` when the full image should be retained. Set `900` only if the footer actually starts at row 900. |
| `class_name`, `group_id` | Verified category and specimen or group identifier, where available. |

Keep images and their corresponding segmentation masks at the original resolution. A complete calibration CSV with the verified footer positions can be used for all methods. Store category directories directly below the measurement image root where possible. The external folder runner derives `class_name` from the first relative directory; use the verified image-to-category mapping if the original data contain additional grouping directories. For direct mask measurement, [data/measurement_manifest.example.csv](data/measurement_manifest.example.csv) and [data/geometry_manifest.example.csv](data/geometry_manifest.example.csv) illustrate the required manifest structure. These manifests use unique `image_id` values, image paths, pixel sizes and optional native-resolution binary regions of interest (ROIs). Relative paths in a manifest are resolved from the directory containing that manifest.

For revised Table 7, use the reviewed manual image-level reference measurements for fiber diameter (μm) and crimp ratio (D/L). Each reference record must identify the corresponding original image. Where mean and median diameters are both available, retain both and compare each with the corresponding automated statistic. The example manifests illustrate file formats. The final experimental reference measurements and calibration records are separate data artifacts.

## 2. GeoSC-Fiber measurement

Use the trained GeoSC-Fiber checkpoint and training configuration from the experiment. The following command loads the trained checkpoint, predicts binary masks and applies the SCM geometric measurement procedure to the listed images:

```sh
python -m geosc_fiber.measurement.measure_run --config configs/geosc.json --images-root data/measurement_images --scales-csv data/scales.csv --confirm-scale --out-dir outputs/measurement/geosc
```

The `--case` and `--seed` options select the trained experiment. The default case is `geosc` and the default seed is `13`. Use the actual settings and checkpoint from the reported experiment. Verify the scale calibration before specifying `--confirm-scale`.

The output includes the image manifest, predicted binary masks, per-image geometric measurements and measurement provenance. The main image-level measurement file in this example is `outputs/measurement/geosc/geometry/summary.csv`.

If compatible binary masks have already been generated, the geometry step can be run independently:

```sh
python -m geosc_fiber.geometry.paper_geometry --manifest data/geometry_manifest.csv --pred-dir outputs/measurement/geosc/predictions/masks --out-dir outputs/geosc_geometry --confirm-scale
```

Name the masks `<image_id>.png` or supply a `prediction_mask_path` for each image in the manifest and omit `--pred-dir`. Match `--split` to the manifest if a split column is present (the default is `train`). Geometry measurement can run on CPU without rerunning model inference.

## 3. External baseline measurement

The six external baselines in revised Table 7 are CutLER, CuVLER, STEGO, UnSAM, VoteCut and U2Seg. Configure their original repositories, checkpoints and model settings in `configs/geosc.json`. Use each upstream method's compatible environment and retain the settings used in the experiments. See [EXPERIMENTS.md](EXPERIMENTS.md) for external dependencies.

For STEGO and U2Seg, provide the foreground mapping determined from unlabeled training images, or the corresponding fixed foreground IDs. VoteCut requires the local configurations and checkpoints of its constituent feature encoders. The direct `votecut` adapter runs the original VoteCut method. The separate VoteCut + DecoderFPN experiment uses the trained shared decoder or its predicted masks.

All six baseline segmentation outputs undergo the same SCM measurement procedure as GeoSC-Fiber. With a complete, verified calibration CSV, run:

```sh
python run_folder_measurement.py --images-root data/measurement_images --config configs/geosc.json --scales-csv data/scales.csv --out-dir outputs/baseline_measurement --device cuda
```

Use `--models` to select one or more baselines if necessary. The default selection includes all six. Keep output directories separate from the raw SEM image directories and choose a fresh output directory for each new run.

The runner writes `measurement_manifest.csv`, `scale_review.csv`, `run_status.json` and `all_models_per_image.csv`, together with each method's predicted masks and geometric measurements.

### Scale review and incomplete runs

If a verified calibration CSV is unavailable, omit `--scales-csv` to use automatic recognition. Review the original scale bars and footer positions for any images listed in `scale_review.csv`. When the initial run has ended, prepare the manual review sheet:

```sh
python complete_folder_measurement.py prepare-scales --previous-run outputs/baseline_measurement
```

Fill the generated `scales_to_fill.csv` with the verified scale information and `bottom_start`. Supply either the known `um_per_px` or the scale-bar label in micrometres and its measured length in pixels.

The following command implements the completion workflow used during manuscript revision, refreshing CuVLER and VoteCut and recovering the remaining measurements:

```sh
python complete_folder_measurement.py finish-baselines --previous-run outputs/baseline_measurement --config configs/geosc.json --device cuda
```

The completed results are written to `outputs/baseline_measurement/baseline_measurement_final`. Use `remeasure` when the task is limited to measuring existing masks after calibration review. Use `retry-baselines` for subsequent missing result rows or missing masks, starting from the latest completed results directory. Its optional `--cached-run` argument points to an older run containing reusable masks. See the command-line `--help` for arguments and output options.

## 4. SCM geometric measurement

### Fiber diameter (Eq. 16)

Foreground connected components are identified from the binary segmentation mask. A principal component analysis (PCA) estimates the major axis of each component. Cross-sections are uniformly sampled along the trimmed axis. The apparent diameter is estimated from the difference between the upper and lower quantiles of the foreground pixel projections onto the cross-sectional normal, multiplied by the calibrated pixel size in μm/px.

The implementation defaults are a lower quantile of 0.05 and an upper quantile of 0.95 (`--width-quantile 0.05`), a 10% trim at each end of the major axis, a cross-sectional half-thickness of 0.75 px and up to 40 sampled cross-sections per connected component. The image-level mean and median aggregate the valid apparent diameter measurements in the image.

### Crimp ratio (Eq. 17)

The foreground mask is skeletonized and divided into segments at endpoints and junctions. Candidate segment connections are evaluated using endpoint direction, local width, grayscale intensity and spatial proximity. Reciprocal best matches are connected when the gap between the best and second-best matching costs satisfies the prescribed margin. The longest reconstructed visible centerline is selected. Its crimp ratio is

$$
C = \frac{D}{L},
$$

where $D$ is the straight-line distance between the two endpoints and $L$ is the arc length of the visible centerline. The ratio is dimensionless. A value closer to one indicates a straighter visible fiber segment. This is a two-dimensional apparent geometric measurement of the visible segment.

The geometry settings and algorithm version are recorded in `geometry_config.json`.

## 5. Image-level evaluation for revised Table 7

The unit of evaluation is an individual SEM image. Export the reviewed manual references, the per-image GeoSC-Fiber measurements and the final merged baseline `all_models_per_image.csv`. Match records using the same image identifier, or a verified correspondence between identifiers, relative paths and fiber categories.

| Measurement quantity | Automated result field | Reference |
|---|---|---|
| Mean apparent fiber diameter (μm) | `mean_apparent_width_um` | Manual mean diameter for the same image |
| Median apparent fiber diameter (μm), when reported | `median_apparent_width_um` | Manual median diameter for the same image |
| Crimp ratio (D/L) | `straightness_D_over_L` | Manual crimp ratio for the same image |

For a given method and measurement quantity, let $y_i$ denote the manual reference and $\hat{y}_i$ the automated measurement for the same image. Calculate the signed error for each valid image pair before aggregation:

$$
e_i = \hat{y}_i - y_i.
$$

The primary error metrics in revised Table 7 are:

$$
\mathrm{MAE} = \frac{1}{n}\sum_{i=1}^{n}|e_i|,
\qquad
\mathrm{RMSE} = \sqrt{\frac{1}{n}\sum_{i=1}^{n}e_i^2},
$$

where $n$ is the number of valid paired images for that method and quantity. The same image-level errors can be used to calculate the additional statistics:

$$
\mathrm{MAPE} = \frac{100}{n_{\ne 0}}\sum_{i:y_i\ne 0}\left|\frac{e_i}{y_i}\right|,
\qquad
\mathrm{MSD} = \frac{1}{n}\sum_{i=1}^{n} e_i.
$$

Here, $n_{\ne 0}$ is the number of valid pairs whose manual reference is nonzero. For category-level summaries, apply the same formulas to the paired images within each category. For the overall image-level comparison, aggregate the individual image errors directly, including all valid pairs for that method and quantity.

Keep every intended image in the evaluation record with its measurement status. An empty mask, missing prediction or image without valid geometric candidates is recorded as a failed or unavailable measurement. Exclude unavailable pairs from numerical error calculations and retain valid-pair counts in the evaluation records. Use the final, reviewed image-level reference and prediction tables for the manuscript comparison.

The geometry runner generates the automated measurements. Final Table 7 values are calculated by pairing these image-level outputs with the reviewed manual reference table. The final reference table and evaluation worksheet or script are required to reproduce the reported numerical values.

## 6. Main output files

| File | Contents |
|---|---|
| `measurement_manifest.csv` | Image IDs, paths, category information and scale calibration. |
| `all_models_per_image.csv` | Merged image-level measurements and measurement status for the external baselines. |
| `geometry/summary.csv` | Image-level mean and median apparent diameter, crimp ratio and individual measurement statuses. |
| `geometry/automatic_widths.csv` | Valid cross-sectional diameter samples and their coordinates. |
| `geometry/candidates.csv` | Candidate reconstructed paths and the selected crimp ratio. |
| `geometry/centerlines.csv` | Coordinates of the selected visible centerline. |
| `geometry/image_status.csv` | Per-image measurement status and failure reason. |
| `geometry/geometry_config.json` | Geometry algorithm version and settings. |
| `geometry/figures/` | Per-image visualization of the geometry results. |
| `run_status.json` / `completion_status.json` | Run and recovery status, including per-method measurement counts. |

## 7. Optional coordinate-level evaluation

The repository also supports geometric matching against individual manual cross-sections and traced centerlines. This workflow is useful when coordinate-level annotations are available.

| Manual annotation | Template | Annotation format |
|---|---|---|
| Fiber diameter | [data/manual_diameter_sections.example.csv](data/manual_diameter_sections.example.csv) | Endpoints of each visible local cross-section, for example exported from Fiji. |
| Crimp ratio | [data/manual_crimp_paths.example.csv](data/manual_crimp_paths.example.csv) | Ordered polyline vertices tracing the visible fiber centerline from one endpoint to the other. |

Coordinates are specified in original-image pixels, with the origin at the upper-left corner, $x$ increasing rightward and $y$ increasing downward. Use consistent `fiber_id` values for annotations belonging to the same fiber within an image. Manual coordinates are used for evaluation; prepare the reference annotations independently of model prediction outputs.

Copy [data/measurement_methods.example.json](data/measurement_methods.example.json) to `data/measurement_methods.json` and configure the model sources under the `methods` key. Each method requires one source:

| JSON field | Description |
|---|---|
| `masks_dir` | Directory of native-resolution binary prediction masks named `<image_id>.png`. |
| `checkpoint` | Compatible trained local model checkpoint, optionally with `threshold` and `local_model`. |
| `external` | External method identifier (`cutler`, `cuvler`, `stego`, `unsam`, `votecut` or `u2seg`), using the supplied GeoSC configuration. |
| `skeleton_of` | Name of another configured segmentation method whose masks are measured using the conventional skeleton and Euclidean distance transform baseline. |

Paths to masks and checkpoints in the JSON are relative to that JSON file. Then run:

```sh
python -m geosc_fiber.measurement.study --manifest data/measurement_manifest.csv --methods data/measurement_methods.json --manual-sections data/manual_diameter_sections.csv --manual-paths data/manual_crimp_paths.csv --config configs/geosc.json --confirm-scale --device cuda --out-dir outputs/measurement_study
```

Either type of manual coordinate annotation may be supplied independently. If all required masks are available, use `--device cpu`. The configuration is required when invoking external adapters. Cross-sections are matched one-to-one by midpoint distance and orientation difference (default tolerances: 6 px and 20°). Selected centerlines are matched by endpoint proximity and path distance (default endpoint tolerance: 8 px; 95th-percentile path distance tolerance: 6 px). Reversed annotation order is permitted. Tolerances must be verified against the image resolution before evaluation.

This workflow writes `individual_pairs.csv`, `per_image_metrics.csv`, `table7_overall.csv` and `table7_common_pairs.csv`. These files report matched geometric objects, image-level summaries derived from matched sections, and results for common successful matches. The individual-pair aggregation weights each matched cross-section or centerline equally. Revised manuscript Table 7 uses the image-level reference pairing and aggregation specified in Section 5 above.
