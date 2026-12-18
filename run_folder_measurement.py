"""Run the six paper baselines directly on a folder of native SEM images.

Place this file next to main_geosc.py. Subdirectories at the first level
identify fiber classes. A known calibration CSV, when supplied, uses
relative_image_path,um_per_px and optionally bottom_start.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
import subprocess

from PIL import Image

from geosc_fiber.data import IMAGE_EXTENSIONS, derived, image_id
from geosc_fiber.experiments.experiments import EXTERNAL
from geosc_fiber.geometry.paper_geometry import run_geometry, table
from geosc_fiber.run import config_load, external
from geosc_fiber.shared import write_json

BASELINES = ("cutler", "cuvler", "stego", "unsam", "votecut", "u2seg")
FOLDER_EXCLUSIONS = {"mask", "masks", "labels", "annotations", "ground_truth", "gt", "roi", "rois"}
MANIFEST_FIELDS = ("image_id", "image_path", "relative_image_path", "class_name", "split",
                   "um_per_px", "bottom_start", "calibration_status", "calibration_source", "calibration_reason")
RESULT_FIELDS = ("model", "class_name", "image_id", "relative_image_path", "calibration_status",
                 "calibration_source", "calibration_reason", "um_per_px", "status", "reason",
                 "diameter_status", "crimp_status", "mean_apparent_width_um", "median_apparent_width_um",
                 "straightness_D_over_L", "n_width_successes")


def scan_images(root, destination):
    return sorted(
        (path for path in root.rglob("*") if path.suffix.lower() in IMAGE_EXTENSIONS and path.is_file()
         and path.resolve().is_relative_to(root) and not path.resolve().is_relative_to(destination)
         and not derived(path, root)
         and not any(part.casefold() in FOLDER_EXCLUSIONS for part in path.relative_to(root).parts[:-1])),
        key=lambda path: path.relative_to(root).as_posix().casefold(),
    )


def manual_scales(path, known_paths):
    if path is None:
        return {}
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"relative_image_path", "um_per_px"}.issubset(reader.fieldnames or []):
            raise ValueError("Scale CSV needs relative_image_path and um_per_px columns.")
        overrides = {}
        paths = {path.casefold(): path for path in known_paths}
        for row in reader:
            reported_path = (row["relative_image_path"] or "").strip().replace("\\", "/")
            key = paths.get(reported_path.casefold())
            if key is None or key in overrides:
                raise ValueError(f"Unknown or duplicate image in scale CSV: {reported_path}")
            scale = float(row["um_per_px"])
            if not math.isfinite(scale) or scale <= 0:
                raise ValueError(f"Expected positive finite um_per_px for {key}")
            bottom = row.get("bottom_start")
            overrides[key] = (scale, int(bottom) if bottom else None)
    return overrides


def prepare_manifest(root, paths, overrides, default_scale, default_footer):
    rows = []
    for path in paths:
        relative = path.relative_to(root)
        row = dict(image_id=image_id(path, root), image_path=str(path.resolve()),
                   relative_image_path=relative.as_posix(), split="test",
                   class_name=relative.parts[0] if len(relative.parts) > 1 else root.name,
                   um_per_px="", bottom_start=default_footer if default_footer is not None else 0,
                   calibration_status="review", calibration_source="", calibration_reason="")
        item = overrides.get(relative.as_posix())
        try:
            with Image.open(path) as image:
                if item is not None:
                    scale, bottom = item
                    if bottom is not None:
                        row["bottom_start"] = bottom
                    row.update(um_per_px=scale, calibration_status="ok", calibration_source="scale_csv")
                elif default_scale is not None:
                    row.update(um_per_px=default_scale, calibration_status="ok", calibration_source="uniform_scale")
                else:
                    from geosc_fiber.measurement.sem_scale import recognize_scale

                    scale = recognize_scale(image)
                    if scale["status"] == "recognized":
                        if default_footer is None:
                            row["bottom_start"] = 900
                        row.update(um_per_px=scale["um_per_px"], sem_label_um=scale["label_um"],
                                   sem_bar_length_px=scale["bar_length_px"], calibration_status="ok",
                                   calibration_source="sem_scale_bar")
                    row["calibration_reason"] = scale["reason"]
                if not 0 <= row["bottom_start"] <= image.height:
                    raise ValueError("bottom_start is outside the image height")
        except (OSError, ValueError) as exc:
            row.update(um_per_px="", calibration_status="review", calibration_reason=str(exc))
        rows.append(row)
    return rows


def infer_external(configuration, model, manifest, destination, device):
    settings = dict(configuration["external"][model])
    arguments = list(settings.get("arguments", []))
    flags = {argument.split("=", 1)[0] for argument in arguments}
    if "--fit-mapping" in flags:
        raise ValueError("Use the foreground mapping frozen during the original segmentation experiment.")
    if "--device" not in flags:
        arguments.extend(["--device", device])
    if "--keep-going" not in flags:
        arguments.append("--keep-going")
    settings["arguments"] = arguments
    configured = {**configuration, "manifest": str(manifest),
                  "external": {**configuration["external"], model: settings}}
    return external(configured, model, seed=0, split="test", out_override=destination)


def run_folder(images_root, config, out_dir=None, models=BASELINES, device="cuda",
               scales_csv=None, um_per_px=None, bottom_start=None, plots=True):
    root = Path(images_root).resolve()
    destination = Path(out_dir).resolve() if out_dir else root / "geosc_measurement_results"
    if not root.is_dir():
        raise FileNotFoundError(f"SEM image folder cannot be opened: {root}")
    if root.is_relative_to(destination):
        raise ValueError("Choose an output folder below or separate from the input image folder.")
    if um_per_px is not None and (not math.isfinite(um_per_px) or um_per_px <= 0):
        raise ValueError("--um-per-px must be a positive finite calibrated pixel size.")
    if bottom_start is not None and bottom_start < 0:
        raise ValueError("--bottom-start must be nonnegative.")
    if len(set(models)) != len(models):
        raise ValueError("Use each model name once.")
    paths = scan_images(root, destination)
    if not paths:
        raise ValueError(f"No native SEM input images found in {root}")
    overrides = manual_scales(scales_csv, {path.relative_to(root).as_posix() for path in paths})
    rows = prepare_manifest(root, paths, overrides, um_per_px, bottom_start)
    configuration = config_load(config)
    destination.mkdir(parents=True, exist_ok=False)
    manifest = destination / "measurement_manifest.csv"
    table(manifest, rows, MANIFEST_FIELDS)
    scale_review = [row for row in rows if row["calibration_status"] != "ok"]
    table(destination / "scale_review.csv", scale_review, MANIFEST_FIELDS)
    print(f"Found {len(rows)} images. Scale review needed for {len(scale_review)}.", flush=True)
    image_info = {row["image_id"]: row for row in rows}
    status = dict(expected_images=len(rows), images_needing_scale_review=len(scale_review),
                  input_root=str(root), configuration=str(Path(config).resolve()),
                  state="running", models={})
    combined = []
    for model in models:
        predictions = destination / model / "predictions"
        geometry = destination / model / "geometry"
        inference_error = ""
        try:
            masks = infer_external(configuration, model, manifest, predictions, device)
        except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
            inference_error = f"{type(exc).__name__}: {exc}"
            masks = predictions / "masks"
        measurements = run_geometry(manifest, masks, geometry, split="test", plots=plots)
        for measured in measurements:
            info = image_info[measured["image_id"]]
            calibration = {key: info[key] for key in (
                "relative_image_path", "calibration_status", "calibration_source", "calibration_reason")}
            combined.append({**calibration, **measured, "model": model})
        status["models"][model] = dict(
            inference_error=inference_error or None,
            masks=len(list(masks.glob("*.png"))),
            diameter_results=sum(row.get("diameter_status") == "ok" for row in measurements),
            crimp_results=sum(row.get("crimp_status") == "ok" for row in measurements),
            failed_images=sum(row.get("status") == "failed" for row in measurements),
        )
        table(destination / "all_models_per_image.csv", combined, RESULT_FIELDS)
        write_json(destination / "run_status.json", status)
    states = status["models"].values()
    status["state"] = ("completed_with_failures" if any(row["inference_error"] or row["failed_images"] for row in states)
                       else "completed")
    write_json(destination / "run_status.json", status)
    print(f"{status['state']}: {destination / 'all_models_per_image.csv'}")
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--models", nargs="+", choices=EXTERNAL, default=BASELINES)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--scales-csv", type=Path)
    parser.add_argument("--um-per-px", type=float, help="Use only if the entire folder has the same calibrated pixel size.")
    parser.add_argument("--bottom-start", type=int, help="One footer position for the folder, with 0 for no footer.")
    parser.add_argument("--no-plots", dest="plots", action="store_false")
    args = parser.parse_args()
    try:
        result = run_folder(**vars(args))
    except (OSError, ValueError, ImportError, KeyError) as exc:
        parser.exit(2, f"Folder measurement stopped: {exc}\n")
    if result["state"] == "completed_with_failures":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
