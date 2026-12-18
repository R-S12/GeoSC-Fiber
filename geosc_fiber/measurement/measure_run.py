"""Run a verified best checkpoint on selected raw images, then measure their geometry.

SEM calibration is read directly from the recognition report, matched by original
file SHA. A manually supplied scale CSV remains supported. All coordinates and
isotropic scales refer to the original images.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path, PureWindowsPath
import re
import subprocess
import sys

import numpy as np
from PIL import Image

try:
    from ..data import IMAGE_EXTENSIONS, derived, image_id, is_within, read_csv
    from ..experiments.experiments import CASES
    from ..run import config_load
    from ..shared import ROOT, sha, write_csv, write_json, read_manifest
except ImportError:
    from data import IMAGE_EXTENSIONS, derived, image_id, is_within, read_csv
    from experiments import CASES
    from run import config_load
    from shared import ROOT, sha, write_csv, write_json, read_manifest


def pixel_sha(path):
    """Match the experiment manifest's decoded RGB digest, including dimensions."""
    with Image.open(path) as image:
        rgb = np.asarray(image.convert("RGB"))
    digest = hashlib.sha256(str(rgb.shape).encode())
    digest.update(rgb.tobytes())
    return digest.hexdigest(), (rgb.shape[1], rgb.shape[0])


def experiment_image_index(manifest):
    paths = {"train": set(), "test": set()}
    hashes = {"train": set(), "test": set()}
    test_count = 0
    for row in read_csv(manifest):
        split = row["split"]
        image = (manifest.parent / row["image_path"]).resolve()
        paths[split].add(image)
        recorded = (row.get("pixel_sha256") or "").lower()
        if re.fullmatch(r"[0-9a-f]{64}", recorded):
            hashes[split].add(recorded)
        if split == "test":
            test_count += 1
            if row.get("mask_path"):
                paths[split].add((manifest.parent / row["mask_path"]).resolve())
            if image.is_file():
                hashes[split].add(pixel_sha(image)[0])
            elif recorded not in hashes[split]:
                raise ValueError(f"Cannot verify evaluation-image exclusion for {image}")
    return paths, hashes, test_count


def positive_scale(value, label):
    try:
        scale = float(value)
    except (TypeError, ValueError):
        scale = float("nan")
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError(f"{label}: supply a finite positive original-image um_per_px")
    return scale


def sem_measurement_entries(images_root, report_path, experiment_manifest, sem_settings):
    """Match original images to complete SEM calibrations, independent of DINOv2 routing."""
    report = json.loads(report_path.read_text(encoding="utf-8-sig"))
    manual_sha = sha(sem_settings["manual_csv"]) if sem_settings.get("manual_csv") else None
    if (report.get("manifest_sha256") != sha(experiment_manifest) or
            report.get("manual_csv_sha256") != manual_sha or report.get("split") not in {"train", "all"}):
        raise ValueError("SEM report has a different manifest or manual calibration source; refresh the recognition report")
    originals = {row["image_id"]: row for row in read_manifest(experiment_manifest)}
    records = report.get("rows")
    if not isinstance(records, list):
        raise ValueError("SEM report must contain calibration rows")
    by_path = {}
    by_hash = {}
    identifiers = set()
    for record in records:
        iid = record.get("image_id")
        if iid not in originals or iid in identifiers:
            raise ValueError("SEM report contains unknown or repeated original image IDs")
        identifiers.add(iid)
        original = originals[iid]
        if record.get("split") != original["split"]:
            raise ValueError(f"{iid}: SEM report split differs from the experiment manifest")
        by_path.setdefault(Path(original["image_path"]).resolve(), []).append(record)
        if original["split"] == "train":
            by_hash.setdefault(record.get("image_sha256"), []).append(record)
    entries = []
    excluded = {"masks", "mask", "labels", "annotations", "gt", "ground_truth"}
    for image in sorted(images_root.rglob("*")):
        if not image.is_file() or image.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        if (derived(image, images_root) or
                any(part.casefold() in excluded for part in image.relative_to(images_root).parts[:-1]) or
                re.search(r"(?i)(?:_mask|_label|_labels|_gt)$", image.stem)):
            continue
        file_sha = sha(image)
        matches = by_path.get(image.resolve()) or by_hash.get(file_sha, [])
        if not matches:
            raise ValueError(f"No SEM calibration matches the original file: {image}")
        if any(record["split"] != "train" for record in matches):
            raise ValueError(f"Annotated evaluation image is reserved for segmentation evaluation: {image}")
        calibrations = []
        for record in matches:
            iid = record["image_id"]
            if (record.get("image_sha256") != file_sha or
                    sha(originals[iid]["image_path"]) != file_sha):
                raise ValueError(f"{iid}: original image hash differs from the SEM calibration")
            if record.get("status") != "recognized" or record.get("source") not in {"auto", "manual"}:
                raise ValueError(f"{iid}: SEM calibration needs review before measurement")
            label = positive_scale(record.get("label_um"), iid)
            span = positive_scale(record.get("bar_length_px"), iid)
            scale = positive_scale(record.get("um_per_px"), iid)
            if not math.isclose(scale, label / span, rel_tol=1e-9, abs_tol=1e-12):
                raise ValueError(f"{iid}: SEM um_per_px is inconsistent with label_um/bar_length_px")
            calibrations.append((label, span, scale, record["source"]))
        if len(set(calibrations)) != 1:
            raise ValueError(f"Conflicting SEM calibrations for the same original file: {image}")
        record = matches[0]
        original = originals[record["image_id"]]
        label, span, scale, source = calibrations[0]
        entries.append(dict(relative_image_path=image.relative_to(images_root).as_posix(), um_per_px=scale,
                            class_name=original.get("class_name", ""), group_id=original.get("group_id", ""),
                            group_source=original.get("group_source") or "experiment_manifest",
                            scale_source="sem_report:" + source, sem_image_id=record["image_id"],
                            sem_label_um=label, sem_bar_length_px=span, sem_image_sha256=file_sha))
    if not entries:
        raise ValueError("No raw measurement images with SEM calibration were found under --images-root")
    return entries


def measurement_rows(images_root, scales_csv, experiment_manifest, entries=None):
    entries = read_csv(scales_csv) if entries is None else entries
    if not entries or not {"relative_image_path", "um_per_px"}.issubset(entries[0]):
        raise ValueError("Scale CSV requires at least one data row and columns relative_image_path,um_per_px")
    paths, hashes, test_count = experiment_image_index(experiment_manifest)
    rows = []
    seen = set()
    excluded_dirs = {"masks", "mask", "labels", "annotations", "gt", "ground_truth"}
    for line, entry in enumerate(entries, start=2):
        label = f"{scales_csv}, data row {line - 1}"
        raw_path = (entry.get("relative_image_path") or "").strip()
        relative = Path(raw_path.replace("\\", "/"))
        if not raw_path or relative.is_absolute() or PureWindowsPath(raw_path).drive or ".." in relative.parts:
            raise ValueError(f"{label}: image path must be relative to --images-root")
        image = (images_root / relative).resolve()
        if not is_within(image, images_root) or image.suffix.lower() not in IMAGE_EXTENSIONS:
            raise ValueError(f"{label}: image must be inside --images-root with a supported image extension")
        if image in paths["test"]:
            raise ValueError(f"{label}: annotated evaluation image or reference-mask path is reserved for segmentation evaluation: {image}")
        if (derived(image, images_root) or any(part.casefold() in excluded_dirs for part in relative.parts[:-1])
                or re.search(r"(?i)(?:_mask|_label|_labels|_gt)$", image.stem)):
            raise ValueError(f"{label}: expected a raw image, found a likely annotation or derived output: {image}")
        scale = positive_scale(entry.get("um_per_px"), label)
        digest, (width, height) = pixel_sha(image)
        file_sha = sha(image)
        if entry.get("sem_image_sha256") and file_sha != entry["sem_image_sha256"]:
            raise ValueError(f"{label}: image changed after SEM calibration matching")
        if digest in hashes["test"]:
            raise ValueError(f"{label}: exact pixel copy of an annotated evaluation image: {image}")
        if digest in seen:
            raise ValueError(f"{label}: duplicate decoded image in measurement batch: {image}")
        seen.add(digest)
        ident = image_id(image, images_root)
        group = (entry.get("group_id") or "").strip()
        training_match = image in paths["train"] or digest in hashes["train"]
        rows.append({
            "image_id": ident, "image_path": str(image), "mask_path": "", "split": "train",
            "class_name": (entry.get("class_name") or "").strip() or "unspecified",
            "group_id": group or ident, "group_source": entry.get("group_source") or ("operator_supplied" if group else "image_id_unverified"),
            "width": width, "height": height, "pixel_sha256": digest, "file_sha256": file_sha,
            "um_per_px": scale, "scale_verified": "operator_confirmed_sem_report" if entry.get("sem_image_id") else "operator_confirmed_original_image",
            "scale_source": (entry.get("scale_source") or "").strip() or "operator_supplied_scale_csv",
            "scale_csv_data_row": line - 1, "relative_image_path": relative.as_posix(),
            "cohort": "matched_training_input" if training_match else "no_known_exact_experiment_match",
        })
        for key in ("sem_image_id", "sem_label_um", "sem_bar_length_px", "sem_image_sha256", "bottom_start"):
            if key in entry:
                rows[-1][key] = entry[key]
    return rows, test_count


def verify_inference(predictions, masks, rows, metadata):
    result = json.loads((predictions / "results_manifest.json").read_text(encoding="utf-8"))
    provenance = {
        "complete": True, "split": "train", "manual_reference_masks_read": False,
        "checkpoint_path": metadata["checkpoint_path"], "checkpoint_sha256": metadata["checkpoint_sha256"],
        "checkpoint_epoch": metadata["checkpoint_epoch"], "checkpoint_selection": metadata["checkpoint_selection"],
        "manifest_sha256": metadata["measurement_manifest_sha256"], "threshold": metadata["threshold"],
    }
    if any(result.get(key) != value for key, value in provenance.items()):
        raise ValueError("Inference provenance differs from the verified best checkpoint or measurement inputs")
    records = result["images"]
    ids = [r["image_id"] for r in records]
    expected = {r["image_id"] for r in rows}
    if len(ids) != len(expected) or set(ids) != expected:
        raise ValueError("Inference records do not exactly match the measurement images")
    mask_hashes = {record["image_id"]: record["mask_sha256"] for record in records}
    if {p.name for p in masks.glob("*.png")} != {f"{iid}.png" for iid in expected}:
        raise ValueError("Prediction masks do not exactly match the measurement image IDs")
    for row in rows:
        iid = row["image_id"]
        mask_path = masks / f"{iid}.png"
        if sha(mask_path) != mask_hashes[iid]:
            raise ValueError(f"Prediction mask changed after inference: {iid}")
        with Image.open(mask_path) as mask:
            if mask.size != (row["width"], row["height"]):
                raise ValueError(f"Prediction mask is not in original image coordinates: {iid}")
    return sum(r["foreground_fraction"] == 0 for r in records)


def run_measurement(config, images_root, scales_csv=None, seed=13, case="geosc", out_dir=None,
                    confirm_scale=False, sem_scale_report=None, bottom_start=900, max_seeds=180, comparison_csv=None,
                    width_quantile=.05):
    if not confirm_scale:
        raise ValueError("Use --confirm-scale after verifying the original-image scale readouts")
    if scales_csv and sem_scale_report:
        raise ValueError("Choose either --scales-csv or --sem-scale-report")
    if case not in CASES or not CASES[case]["model"]:
        raise ValueError("Measurement requires a trained segmentation case with a best.pt checkpoint")
    try:
        from ..segmentation.train import predict, resolve_checkpoint
    except ImportError:
        from train import predict, resolve_checkpoint
    config_path = Path(config).resolve()
    c = config_load(config_path)
    experiment_manifest = Path(c["manifest"])
    base = Path(c["output_root"]) / "results" / case / f"seed_{seed}"
    training_dir = base / "training"
    checkpoint = resolve_checkpoint(training_dir, c["manifest"], require_best=True).resolve()
    training_config_path = training_dir / "run_config.json"
    training_config = json.loads(training_config_path.read_text(encoding="utf-8"))
    if training_config.get("seed") != seed or training_config.get("model") != CASES[case]["model"]:
        raise ValueError("Checkpoint training seed or segmentation model does not match the requested case")
    checkpoint_sha256 = training_config["best_checkpoint_sha256"]
    threshold = float(c.get("threshold", 0.5))
    if not 0 < threshold < 1:
        raise ValueError("Configured probability threshold must be between 0 and 1")
    images_root = Path(images_root).resolve()
    if not images_root.is_dir():
        raise NotADirectoryError(images_root)
    out = (Path(out_dir) if out_dir else base / "measurement").resolve()
    if is_within(out, images_root):
        raise ValueError("Measurement output directory must be outside --images-root")
    if out.exists():
        raise FileExistsError(f"Measurement output already exists. Choose a new --out-dir: {out}")
    if scales_csv:
        scale_input = Path(scales_csv).resolve()
        source_kind = "manual_scale_csv"
    else:
        source_kind = "sem_recognition_report"
        reports = ([Path(sem_scale_report).resolve()] if sem_scale_report else
                   [Path(c["features_dir"]) / f"sem_scales_{split}.json" for split in ("train", "all")])
        scale_input = next((path for path in reports if path.is_file()), None)
        if scale_input is None:
            raise ValueError("No SEM recognition report found. Run SEM recognition first, "
                             "or provide --sem-scale-report / --scales-csv.")
    scale_digest = sha(scale_input)
    entries = (sem_measurement_entries(images_root, scale_input, experiment_manifest, c.get("sem_scale", {}))
               if source_kind == "sem_recognition_report" else None)
    rows, test_count = measurement_rows(images_root, scale_input, experiment_manifest, entries=entries)
    if sha(scale_input) != scale_digest:
        raise ValueError("Scale source changed while preparing the measurement manifest")

    out.mkdir(parents=True, exist_ok=False)
    manifest = out / "measurement_manifest.csv"
    predictions = out / "predictions"
    geometry = out / "geometry"
    provenance_path = out / "measurement_run.json"
    write_csv(manifest, rows)
    resolved_scales = out / "resolved_scales.csv"
    write_csv(resolved_scales, [{key: row.get(key) for key in (
        "relative_image_path", "um_per_px", "scale_source", "sem_image_id",
        "sem_label_um", "sem_bar_length_px", "file_sha256")} for row in rows])
    metadata = {
        "status": "running", "complete": False, "case": case, "seed": seed,
        "purpose": "frozen inference and apparent 2D geometry on operator-listed raw images",
        "checkpoint_path": str(checkpoint), "checkpoint_sha256": checkpoint_sha256,
        "checkpoint_epoch": training_config["best_epoch"],
        "checkpoint_selection": training_config.get("checkpoint_selection"),
        "training_run_config": str(training_config_path), "training_run_config_sha256": sha(training_config_path),
        "config_path": str(config_path), "config_sha256": sha(config_path),
        "experiment_manifest": str(experiment_manifest), "experiment_manifest_sha256": sha(experiment_manifest),
        "measurement_manifest": str(manifest), "measurement_manifest_sha256": sha(manifest),
        "images_root": str(images_root),
        "scales_csv": str(scale_input) if source_kind == "manual_scale_csv" else None,
        "scales_csv_sha256": scale_digest if source_kind == "manual_scale_csv" else None,
        "sem_scale_report": str(scale_input) if source_kind == "sem_recognition_report" else None,
        "sem_scale_report_sha256": scale_digest if source_kind == "sem_recognition_report" else None,
        "scale_source_kind": source_kind, "resolved_scales": str(resolved_scales),
        "resolved_scales_sha256": sha(resolved_scales),
        "scale_confirmation": "operator confirmed original-image isotropic um_per_px",
        "evaluation_images_checked": test_count, "evaluation_exclusion": "source paths and exact decoded RGB SHA-256",
        "cohort_counts": dict(Counter(r["cohort"] for r in rows)),
        "inference_split_tag": "train (annotation-free routing in predict; inference only)",
        "manual_reference_masks_read": False, "optimizer_run": False,
        "threshold": threshold, "device": c.get("device", "cuda"), "output_dir": str(out),
        "prediction_dir": str(predictions), "mask_dir": str(predictions / "masks"),
        "inference_manifest": str(predictions / "results_manifest.json"), "geometry_dir": str(geometry),
        "geometry_status": str(geometry / "image_status.csv"), "geometry_config": str(geometry / "geometry_config.json"),
        "automatic_widths": str(geometry / "automatic_widths.csv"), "candidates": str(geometry / "candidates.csv"),
        "centerlines": str(geometry / "centerlines.csv"), "images_expected": len(rows),
        "geometry_method":"scm","geometry_figures":str(geometry/"figures"),
        "geometry_summary":str(geometry/"summary.csv"),
        "category_report":str(geometry/"category_report"),
        "comparison_csv":str(Path(comparison_csv).resolve()) if comparison_csv else None,
    }
    write_json(provenance_path, metadata)
    stage = "prediction"
    try:
        masks = predict(manifest, checkpoint, predictions, metadata["device"], split="train", threshold=threshold)
        metadata["empty_prediction_images"] = verify_inference(predictions, masks, rows, metadata)
        stage = "geometry"
        geometry_command=[
            sys.executable, "-m", "geosc_fiber.geometry.paper_geometry",
            "--manifest", str(manifest), "--pred-dir", str(masks), "--out-dir", str(geometry),
            "--split", "train", "--confirm-scale",
        ]
        geometry_command.extend(["--bottom-start", str(bottom_start), "--width-quantile", str(width_quantile)])
        subprocess.run(geometry_command,cwd=ROOT,check=True)
        statuses = read_csv(geometry / "image_status.csv")
        expected = {r["image_id"] for r in rows}
        if len(statuses) != len(expected) or {r["image_id"] for r in statuses} != expected:
            raise ValueError("Geometry statuses do not exactly match the measurement images")
        counts = Counter(r["status"] for r in statuses)
        metadata["geometry_status_counts"] = dict(counts)
        if set(counts) - {"ok", "no_valid_candidates"}:
            raise ValueError(f"Geometry reported failures. See {geometry / 'image_status.csv'}")
        widths = [r for r in read_csv(geometry / "automatic_widths.csv") if r["status"] == "ok"]
        for width in widths:
            positive_scale(width["predicted_um"], f"Invalid width for {width['image_id']}")
        usable = len({r["image_id"] for r in widths})
        metadata.update(images_with_usable_widths=usable, usable_width_count=len(widths))
        stage = "input_integrity"
        if sha(scale_input) != scale_digest:
            raise ValueError("Calibration source changed during measurement")
        for row in rows:
            if sha(row["image_path"]) != row["file_sha256"]:
                raise ValueError(f"Raw image changed during measurement: {row['image_path']}")
        stage = "category_reporting"
        from .measure_summary import build_report
        build_report(geometry, comparison_csv=comparison_csv)
        status = "completed" if usable == len(rows) else "completed_with_partial_widths" if usable else "completed_no_usable_widths"
        metadata.update(status=status, complete=True)
    except Exception as exc:
        metadata.update(status="failed", complete=False, failed_stage=stage, error=str(exc))
        raise
    finally:
        write_json(provenance_path, metadata)
    print(f"{metadata['status']}: usable widths on {usable}/{len(rows)} images. Provenance: {provenance_path}")
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--images-root", required=True)
    scale_source = parser.add_mutually_exclusive_group()
    scale_source.add_argument("--scales-csv", help="manual CSV with relative_image_path,um_per_px")
    scale_source.add_argument("--sem-scale-report", help="SEM recognition JSON; defaults to the configured feature directory's train/all report")
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--case", choices=[name for name, case in CASES.items() if case["model"]], default="geosc")
    parser.add_argument("--out-dir", help="new directory; defaults to results/CASE/seed_N/measurement under output_root")
    parser.add_argument("--confirm-scale", action="store_true", help="confirm the recognized or supplied original-image calibration")
    parser.add_argument("--bottom-start",type=int,default=900,help="native pixel row where SEM footer begins; 0 disables footer exclusion")
    parser.add_argument("--max-seeds", type=int, default=180, help=argparse.SUPPRESS)
    parser.add_argument("--width-quantile", type=float, default=.05)
    parser.add_argument("--comparison-csv",help="optional real DiameterJ/manual measurements for category boxplots")
    args = parser.parse_args()
    try:
        run_measurement(**vars(args))
    except (ValueError, OSError, KeyError, subprocess.CalledProcessError) as exc:
        parser.exit(2, f"Measurement run stopped: {exc}\n")


if __name__ == "__main__":
    main()
