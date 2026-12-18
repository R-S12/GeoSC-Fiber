"""Run manuscript measurements and paired Table 7 evaluation for multiple models."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image

from ..experiments.experiments import EXTERNAL
from ..geometry.paper_geometry import manifest_rows, run_geometry, table
from ..geometry.paper_measurement import resolve_scale
from ..run import config_load, external
from ..shared import sha, write_json
from .paired_metrics import TOLERANCES, evaluate_method, load_references, reports

SOURCES = ("masks_dir", "checkpoint", "external", "skeleton_of")


def method_plan(plan_path):
    plan_path = Path(plan_path).resolve()
    methods = json.loads(plan_path.read_text(encoding="utf-8-sig"))["methods"]
    if not isinstance(methods, dict) or not methods:
        raise ValueError("List model names and sources under the methods key")
    plan = {}
    for name, settings in methods.items():
        if not name.strip() or name in {".", ".."} or any(char in name for char in '/\\:*?"<>|'):
            raise ValueError(f"Invalid model name: {name!r}")
        if name.casefold() in {key.casefold() for key in plan}:
            raise ValueError(f"Duplicate model name: {name}")
        chosen = [field for field in SOURCES if settings.get(field)]
        if len(chosen) != 1:
            raise ValueError(f"{name}: supply exactly one model source from {', '.join(SOURCES)}")
        source = chosen[0]
        value = settings[source]
        if source in {"masks_dir", "checkpoint"}:
            value = str((plan_path.parent / value).resolve())
        if source == "external" and value not in EXTERNAL:
            raise ValueError(f"{name}: unknown paper external model {value!r}")
        local_model = settings.get("local_model")
        threshold = float(settings.get("threshold", .5))
        if not 0 < threshold < 1:
            raise ValueError(f"{name}: threshold must be in (0, 1)")
        plan[name] = dict(source=source, value=value, threshold=threshold,
                          local_model=str((plan_path.parent / local_model).resolve()) if local_model else None)
    for name, settings in plan.items():
        if settings["source"] == "skeleton_of":
            parent = plan.get(settings["value"])
            if not parent or parent["source"] == "skeleton_of":
                raise ValueError(f"{name}: skeleton_of must name a segmentation method in this plan")
    return plan


def prepare_images(manifest, split):
    manifest = Path(manifest).resolve()
    images, inference = {}, []
    digests = set()
    for row in manifest_rows(manifest, split):
        if row.get("mask_path"):
            raise ValueError("Use an independent measurement manifest with no segmentation reference masks")
        image = (manifest.parent / row["image_path"]).resolve()
        with Image.open(image) as handle:
            size = handle.size
        digest = sha(image)
        if digest in digests:
            raise ValueError(f"Duplicate measurement image: {image}")
        digests.add(digest)
        scale, _ = resolve_scale(row, digest)
        roi = (manifest.parent / row["roi_path"]).resolve() if row.get("roi_path") else None
        common = dict(image_id=row["image_id"], class_name=row.get("class_name") or "unspecified",
                      group_id=row.get("group_id") or "")
        images[row["image_id"]] = dict(**common, size=size, scale=scale)
        inference.append({**row, "image_path": str(image), "roi_path": str(roi) if roi else "",
                          "split": "train", "mask_path": "", "um_per_px": scale,
                          "class_name": common["class_name"], "group_id": common["group_id"]})
    return images, inference


def generate_masks(name, settings, manifest, destination, config, device):
    source, value = settings["source"], settings["value"]
    if source == "masks_dir":
        return Path(value)
    if source == "checkpoint":
        from ..segmentation.train import predict

        return predict(manifest, value, destination, device=device, split="train",
                       threshold=settings["threshold"], local_model=settings["local_model"])
    if config is None:
        raise ValueError(f"{name}: --config is required to run an external method")
    configured = {**config, "manifest": str(manifest)}
    external_options = {**configured["external"][value]}
    arguments = external_options.get("arguments", [])
    flags = {item.split("=", 1)[0] for item in arguments}
    if "--fit-mapping" in flags:
        raise ValueError("Use a frozen training-fitted foreground mapping for STEGO/U2Seg")
    if "--device" not in flags:
        arguments = [*arguments, "--device", device]
    if "--keep-going" not in flags:
        arguments = [*arguments, "--keep-going"]
    external_options["arguments"] = arguments
    configured["external"] = {**configured["external"], value: external_options}
    return external(configured, value, seed=0, split="train", out_override=destination)


def run_study(manifest, methods, out_dir, manual_sections=None, manual_paths=None, *, config=None,
              device="cpu", split="train", bottom_start=900, width_quantile=.05, plots=True,
              section_px=6., angle_deg=20., endpoint_px=8., path_px=6.):
    if not manual_sections and not manual_paths:
        raise ValueError("Provide at least one Fiji manual reference CSV")
    limits = dict(section_px=section_px, angle_deg=angle_deg, endpoint_px=endpoint_px, path_px=path_px)
    if any(not np.isfinite(value) or value <= 0 for value in limits.values()) or angle_deg > 90:
        raise ValueError("Require positive finite tolerances and a section angle at most 90 degrees")
    if not 0 <= width_quantile < .5 or bottom_start < 0:
        raise ValueError("Invalid width quantile or bottom-start")
    models = method_plan(methods)
    images, inference = prepare_images(manifest, split)
    references = load_references(images, manual_sections, manual_paths)
    configuration = config_load(config) if config else None
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=False)
    inference_manifest = out / "measurement_manifest.csv"
    table(inference_manifest, inference, ("image_id", "image_path", "um_per_px", "class_name", "group_id", "split"))
    meta = dict(status="running", source_manifest_sha256=sha(manifest), methods_plan_sha256=sha(methods),
                inference_manifest_sha256=sha(inference_manifest),
                manual_sections_sha256=sha(manual_sections) if manual_sections else None,
                manual_paths_sha256=sha(manual_paths) if manual_paths else None,
                match_tolerances=limits, device=device, expected_images=len(images), methods={})
    write_json(out / "study_run.json", meta)
    pairs, per_image, masks = [], [], {}
    order = sorted(models, key=lambda name: models[name]["source"] == "skeleton_of")
    for name in order:
        settings = models[name]
        destination = out / "models" / name
        prediction_directory = destination / "predictions"
        geometry_dir = destination / "geometry"
        source = settings["source"]
        inference_failure = ""
        try:
            if source == "skeleton_of":
                masks[name] = masks[settings["value"]]
            else:
                masks[name] = generate_masks(name, settings, inference_manifest, prediction_directory,
                                             configuration, device)
        except (ValueError, OSError, KeyError, RuntimeError, ImportError, subprocess.CalledProcessError) as exc:
            inference_failure = f"{type(exc).__name__}: {exc}"
            masks[name] = prediction_directory / "masks"
        strategy = "skeleton_edt" if source == "skeleton_of" else "scm"
        measured = run_geometry(inference_manifest, masks[name], geometry_dir, bottom_start=bottom_start,
                                method=strategy, width_quantile=width_quantile, plots=plots)
        method_pairs, metrics = evaluate_method(name, geometry_dir, images, references, limits)
        pairs.extend(method_pairs)
        per_image.extend(metrics)
        meta["methods"][name] = dict(**settings, geometry=str(geometry_dir), masks=str(masks[name]),
                                     images_measured=sum(row["status"] == "ok" for row in measured),
                                     images_failed=sum(row["status"] == "failed" for row in measured),
                                     inference_error=inference_failure or None)
        write_json(out / "study_run.json", meta)
    reports(out, pairs, per_image, list(models))
    states = meta["methods"].values()
    meta["status"] = ("completed_with_failures" if any(row["images_failed"] or row["inference_error"] for row in states)
                      else "completed")
    write_json(out / "study_run.json", meta)
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--methods", required=True, help="JSON mapping model names to masks_dir, checkpoint, external or skeleton_of")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--manual-sections")
    parser.add_argument("--manual-paths")
    parser.add_argument("--config", help="GeoSC JSON for official external models and their environments")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--split", default="train")
    parser.add_argument("--bottom-start", type=int, default=900)
    parser.add_argument("--width-quantile", type=float, default=.05)
    parser.add_argument("--confirm-scale", action="store_true")
    parser.add_argument("--no-plots", dest="plots", action="store_false")
    for key, default in TOLERANCES.items():
        parser.add_argument("--" + key.replace("_", "-"), type=float, default=default)
    args = vars(parser.parse_args())
    if not args.pop("confirm_scale"):
        parser.error("Confirm the original-image calibration with --confirm-scale")
    try:
        result = run_study(**args)
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(2, f"Measurement study stopped: {exc}\n")
    print(result["status"])
    if result["status"] == "completed_with_failures":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
