"""Repair the CuVLER adapter and complete scale-dependent SEM measurements."""

import argparse
import ast
import csv
import json
import math
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile

from PIL import Image

from geosc_fiber.geometry.paper_geometry import read_csv, run_geometry, table
from geosc_fiber.run import config_load
from geosc_fiber.shared import write_json
from run_folder_measurement import BASELINES, RESULT_FIELDS, infer_external


SCALE_FIELDS = ("image_id", "relative_image_path", "class_name", "image_path",
                "scale_label_um", "bar_length_px", "um_per_px", "bottom_start",
                "calibration_reason")
CALIBRATION_FIELDS = ("relative_image_path", "calibration_status", "calibration_source",
                      "calibration_reason", "um_per_px")


def fix_cuvler():
    path = Path(__file__).resolve().parent / "geosc_fiber" / "experiments" / "external_models.py"
    original = path.read_bytes()
    lines = original.splitlines(keepends=True)
    tree = ast.parse(original, filename=str(path))
    adapter = next(node for node in tree.body if isinstance(node, ast.ClassDef)
                   and node.name == "DetectronAdapter")
    branch = next(node for node in ast.walk(adapter) if isinstance(node, ast.If)
                  and ast.unparse(node.test) == "args.method == 'cuvler'")
    targets = [node.lineno - 1 for node in branch.body if isinstance(node, ast.Expr)
               and ast.unparse(node.value) == "importlib.import_module('modeling')"]
    if not targets:
        print("CuVLER already has no duplicate top-level modeling import.")
        return
    if len(targets) != 1:
        raise ValueError("Unexpected CuVLER branch. Inspect the adapter before replacing it.")
    del lines[targets[0]]
    updated = b"".join(lines)
    replace_adapter(path, original, updated, "cuvler")


def fix_votecut():
    path = Path(__file__).resolve().parent / "geosc_fiber" / "experiments" / "external_models.py"
    original = path.read_bytes()
    lines = original.splitlines(keepends=True)
    tree = ast.parse(original, filename=str(path))
    adapter = next(node for node in tree.body if isinstance(node, ast.ClassDef)
                   and node.name == "VoteCutAdapter")
    constructor = next(node for node in adapter.body if isinstance(node, ast.FunctionDef)
                       and node.name == "__init__")
    if any(isinstance(node, ast.Assign) and ast.unparse(node) == "self.load_eigs = scope['load_eig_vecs']"
           for node in constructor.body):
        print("VoteCut already loads the eigenvector reader directly.")
        return
    maker = next(node for node in constructor.body if isinstance(node, ast.Assign)
                 and ast.unparse(node) == "maker = load_source('_geosc_official_vote_create', repo / 'create_pseudo_masks.py')")
    binding = next(node for node in constructor.body if isinstance(node, ast.Assign)
                   and ast.unparse(node) == "self.load_eigs = maker.load_eig_vecs")
    if maker.end_lineno + 1 != binding.lineno:
        raise ValueError("Unexpected VoteCut reader setup in the adapter")
    new_code = '''        import ast
        # Use the official reader without importing the separate COCO exporter.
        source = repo / 'create_pseudo_masks.py'
        functions = ast.parse(source.read_bytes(), filename=str(source)).body
        reader = next((node for node in functions if isinstance(node, ast.FunctionDef)
                       and node.name == 'load_eig_vecs'), None)
        if reader is None:
            raise ImportError(f'Official VoteCut eigenvector reader missing in {source}')
        scope = {'torch': torch, 'os': os}
        exec(compile(ast.Module(body=[reader], type_ignores=[]), str(source), 'exec'), scope)
        self.load_eigs = scope['load_eig_vecs']
'''
    newline = b"\r\n" if lines[maker.lineno - 1].endswith(b"\r\n") else b"\n"
    replacement = new_code.encode().replace(b"\n", newline)
    lines[maker.lineno - 1:binding.end_lineno] = [replacement]
    replace_adapter(path, original, b"".join(lines), "votecut")


def replace_adapter(path, original, updated, method):
    ast.parse(updated, filename=str(path))
    backup = path.with_suffix(f".py.before_{method}_fix")
    if backup.exists():
        if backup.read_bytes() != original:
            raise ValueError(f"Existing backup differs from current file: {backup}")
    else:
        with backup.open("xb") as stream:
            stream.write(original)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(updated)
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    model_name = {"cuvler": "CuVLER", "votecut": "VoteCut"}[method]
    print(f"{model_name} adapter fixed. Backup: {backup}")


def prepare_scales(previous):
    rows = read_csv(previous / "scale_review.csv")
    target = previous / "scales_to_fill.csv"
    with target.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=SCALE_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows({**row, "scale_label_um": "", "bar_length_px": "",
                          "um_per_px": "", "bottom_start": ""} for row in rows)
    print(f"{len(rows)} images in {target}")


def positive(text, field, image_id):
    number = float(text)
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{image_id}: {field} must be finite and positive")
    return number


def add_scales(records, scale_rows, confirmed):
    fixed = set()
    for raw in scale_rows:
        row = {name: (value or "").strip() for name, value in raw.items() if name}
        length, pixels, pitch = (row.get(key) for key in ("scale_label_um", "bar_length_px", "um_per_px"))
        if not any((length, pixels, pitch)):
            continue
        image_id = row["image_id"]
        if image_id not in confirmed or image_id in fixed:
            raise ValueError(f"Unexpected or duplicate scale record: {image_id}")
        image = records[image_id]
        if row["relative_image_path"] != image["relative_image_path"]:
            raise ValueError(f"{image_id}: image path does not match the original manifest")
        if bool(length) != bool(pixels):
            raise ValueError(f"{image_id}: enter both scale_label_um and bar_length_px")
        calculated = None
        if length:
            label = positive(length, "scale_label_um", image_id)
            span = positive(pixels, "bar_length_px", image_id)
            calculated = label / span
            image.update(sem_label_um=label, sem_bar_length_px=span)
        if pitch:
            supplied = positive(pitch, "um_per_px", image_id)
            if calculated is not None and not math.isclose(calculated, supplied, rel_tol=1e-6):
                raise ValueError(f"{image_id}: um_per_px disagrees with scale_label_um / bar_length_px")
            if calculated is None:
                calculated = supplied
        if not row.get("bottom_start"):
            raise ValueError(f"{image_id}: enter bottom_start, with 0 for no instrument footer")
        bottom_start = int(row["bottom_start"])
        with Image.open(image["image_path"]) as source:
            if not 0 <= bottom_start <= source.height:
                raise ValueError(f"{image_id}: bottom_start is outside the image")
        image.update(um_per_px=calculated, bottom_start=bottom_start, calibration_status="ok",
                     calibration_source="manual_scale_review", calibration_reason="")
        fixed.add(image_id)
    if not fixed:
        raise ValueError("No filled scale measurements found in the CSV")
    return fixed


def measure_masks(images, model, output, combined):
    manifest = output / "manifest.csv"
    table(manifest, images, ("image_id", "image_path", "prediction_mask_path", "um_per_px"))
    by_id = {image["image_id"]: image for image in images}
    measured = run_geometry(manifest, None, output / "geometry", split="test")
    for result in measured:
        image_id = result["image_id"]
        image = by_id[image_id]
        calibration = {key: image.get(key, "") for key in CALIBRATION_FIELDS}
        combined[model, image_id] = {**calibration, **result, "model": model}


def complete_model(model, targets, cached_masks, output, configuration, device, combined):
    output.mkdir(parents=True)
    selected = []
    missing = []
    error = None
    for image in targets:
        mask = cached_masks / f"{image['image_id']}.png" if cached_masks else None
        if mask and mask.is_file():
            selected.append({**image, "prediction_mask_path": str(mask)})
        else:
            missing.append(image)
    reused = len(selected)
    submitted = 0
    if missing and configuration is not None:
        submitted = len(missing)
        input_manifest = output / "inference_manifest.csv"
        table(input_manifest, missing, ("image_id", "image_path", "split"))
        predictions = output / "predictions"
        try:
            masks = infer_external(configuration, model, input_manifest, predictions, device)
        except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
            error = f"{type(exc).__name__}: {exc}"
            masks = predictions / "masks"
        remaining = []
        for image in missing:
            image_id = image["image_id"]
            mask = masks / f"{image_id}.png"
            if mask.is_file():
                selected.append({**image, "prediction_mask_path": str(mask)})
                continue
            remaining.append(image)
            calibration = {key: image.get(key, "") for key in CALIBRATION_FIELDS}
            combined[model, image_id] = {
                **calibration, "model": model, "image_id": image_id, "class_name": image["class_name"],
                "status": "failed", "diameter_status": "failed", "crimp_status": "failed",
                "reason": "No mask generated in this run. See the model output and completion_status.json.",
            }
        missing = remaining
    if selected:
        measure_masks(selected, model, output, combined)
    return {"target_images": len(targets), "reused_masks": reused, "inference_images": submitted,
            "new_masks": len(selected) - reused, "remeasured_images": len(selected),
            "missing_mask_image_ids": [image["image_id"] for image in missing], "inference_error": error}


def remeasure(previous, scales, output, rerun_models, config, device, *, finish_baselines=False):
    prior_status = json.loads((previous / "run_status.json").read_text(encoding="utf-8-sig"))
    if prior_status.get("state") == "running":
        raise ValueError("The original run still reports 'running'. Finish it before completing measurements.")
    original = read_csv(previous / "measurement_manifest.csv")
    records = {row["image_id"]: row for row in original}
    old_results = read_csv(previous / "all_models_per_image.csv")
    combined = {(row["model"], row["image_id"]): row for row in old_results}
    if len(combined) != len(old_results) or len(records) != len(original):
        raise ValueError("Duplicate model/image IDs in the original results")
    review_ids = {row["image_id"] for row in read_csv(previous / "scale_review.csv")}
    scales = scales or previous / "scales_to_fill.csv"
    fixed = add_scales(records, read_csv(scales), review_ids)
    if finish_baselines and fixed != review_ids:
        missing = ", ".join(row["relative_image_path"] for key, row in records.items()
                            if key in review_ids - fixed)
        raise ValueError(f"Complete the remaining scale entries before rerunning the baselines: {missing}")
    configuration = config_load(config) if rerun_models or finish_baselines else None
    output = (output or previous / ("baseline_measurement_final" if finish_baselines else "scale_remeasure")).resolve()
    output.mkdir(parents=True)
    status = {"previous_run": str(previous), "scales_filled": len(fixed),
              "scales_still_needing_review": len(review_ids - fixed), "models": {}}
    final_path = output / "all_models_per_image.csv"
    table(output / "measurement_manifest.csv", records.values(), ("image_id", "image_path", "um_per_px"))
    table(final_path, combined.values(), RESULT_FIELDS)
    write_json(output / "completion_status.json", status)
    reviewed = [row for key, row in records.items() if key in fixed]
    incomplete = []
    for model in (*[name for name in BASELINES if name not in rerun_models], *rerun_models):
        rerun = model in rerun_models
        targets = original if rerun else reviewed
        if finish_baselines and not rerun:
            targets = [row for image_id, row in records.items()
                       if image_id in fixed or (model, image_id) not in combined]
        cached_masks = None if rerun else previous / model / "predictions" / "masks"
        run_config = configuration if rerun or finish_baselines else None
        print(f"{model}: processing {len(targets)} images", flush=True)
        model_status = complete_model(model, targets, cached_masks, output / model, run_config, device, combined)
        update_metric_totals(model_status, combined, records, model)
        status["models"][model] = model_status
        table(final_path, combined.values(), RESULT_FIELDS)
        if run_config is not None and (model_status["inference_error"] or model_status["missing_mask_image_ids"]):
            incomplete.append(model)
        write_json(output / "completion_status.json", status)
    if incomplete:
        print(f"Check completion_status.json for inference issues: {', '.join(incomplete)}", flush=True)
        print(f"Available results: {final_path}", flush=True)
        return 2
    print(f"Completed table: {final_path}", flush=True)
    return 0


def retry_baselines(previous, output, models, config, device, cached_run=None):
    status = json.loads((previous / "completion_status.json").read_text(encoding="utf-8-sig"))
    images = read_csv(previous / "measurement_manifest.csv")
    records = {row["image_id"]: row for row in images}
    results = read_csv(previous / "all_models_per_image.csv")
    combined = {(row["model"], row["image_id"]): row for row in results}
    if len(records) != len(images) or len(combined) != len(results):
        raise ValueError("Duplicate model/image IDs in the previous results")
    targets = {}
    for model in dict.fromkeys(models):
        missing_masks = set(status["models"].get(model, {}).get("missing_mask_image_ids", []))
        if missing_masks - records.keys():
            raise ValueError(f"{model}: missing-mask IDs do not match the measurement manifest")
        selected = [row for image_id, row in records.items()
                    if image_id in missing_masks or (model, image_id) not in combined]
        if selected:
            targets[model] = selected
        else:
            print(f"{model}: all result rows and masks are accounted for", flush=True)
    if not targets:
        return 0
    configuration = config_load(config)
    if cached_run:
        cached_run = cached_run.resolve()
    output = (output or previous / "retry").resolve()
    output.mkdir(parents=True)
    status["previous_run"] = str(previous)
    final_path = output / "all_models_per_image.csv"
    table(output / "measurement_manifest.csv", images, ("image_id", "image_path", "um_per_px"))
    table(final_path, combined.values(), RESULT_FIELDS)
    incomplete = []
    for model, selected in targets.items():
        print(f"{model}: recovering {len(selected)} images with missing results or masks", flush=True)
        cached_masks = cached_run / model / "predictions" / "masks" if cached_run else None
        metrics = complete_model(model, selected, cached_masks, output / model, configuration, device, combined)
        update_metric_totals(metrics, combined, records, model)
        status["models"][model] = metrics
        if metrics["inference_error"] or metrics["missing_mask_image_ids"]:
            incomplete.append(model)
        table(final_path, combined.values(), RESULT_FIELDS)
        write_json(output / "completion_status.json", status)
    print(f"Available results: {final_path}", flush=True)
    return 2 if incomplete else 0


def update_metric_totals(status, combined, records, model):
    rows = [combined[model, image_id] for image_id in records if (model, image_id) in combined]
    status["result_rows"] = len(rows)
    status["diameter_results"] = sum(row.get("diameter_status") == "ok" for row in rows)
    status["crimp_results"] = sum(row.get("crimp_status") == "ok" for row in rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("fix-cuvler")
    commands.add_parser("fix-votecut")
    retry = commands.add_parser("retry-baselines")
    retry.add_argument("--from-run", type=Path, required=True)
    retry.add_argument("--models", nargs="+", choices=BASELINES, required=True)
    retry.add_argument("--cached-run", type=Path,
                       help="Older run directory to search for saved masks")
    retry.add_argument("--out-dir", type=Path)
    retry.add_argument("--config", type=Path, default=Path("configs/geosc.json"))
    retry.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    for name in ("prepare-scales", "remeasure", "finish-baselines"):
        entry = commands.add_parser(name)
        entry.add_argument("--previous-run", type=Path, required=True)
        if name != "prepare-scales":
            entry.add_argument("--scales-csv", type=Path)
            entry.add_argument("--out-dir", type=Path)
            entry.add_argument("--config", type=Path, default=Path("configs/geosc.json"))
            entry.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
        if name == "remeasure":
            entry.add_argument("--retry-cuvler", action="store_true")
    args = parser.parse_args()
    try:
        if args.command == "fix-cuvler":
            fix_cuvler()
            return 0
        if args.command == "fix-votecut":
            fix_votecut()
            return 0
        if args.command == "retry-baselines":
            return retry_baselines(args.from_run.resolve(), args.out_dir, args.models, args.config,
                                   args.device, args.cached_run)
        previous = args.previous_run.resolve()
        if args.command == "prepare-scales":
            prepare_scales(previous)
            return 0
        if args.command == "finish-baselines":
            return remeasure(previous, args.scales_csv, args.out_dir, ("cuvler", "votecut"),
                             args.config, args.device, finish_baselines=True)
        rerun_models = ("cuvler",) if args.retry_cuvler else ()
        return remeasure(previous, args.scales_csv, args.out_dir, rerun_models, args.config, args.device)
    except (OSError, ValueError, KeyError, StopIteration) as exc:
        parser.exit(2, f"Completion stopped: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
