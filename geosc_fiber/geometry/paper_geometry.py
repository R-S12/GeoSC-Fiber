"""Measure manuscript-defined diameter and crimp ratio from native binary masks."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

from ..shared import sha, write_json
from .manuscript_paths import arc_positions
from .paper_measurement import ALGORITHM_VERSION, OPTIONS, SELECTION_RULE, process, render, resolve_scale


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def table(path, rows, columns):
    with Path(path).open("w", encoding="utf-8-sig", newline="") as stream:
        fields = list(dict.fromkeys([*columns, *(key for row in rows for key in row)]))
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def manifest_rows(manifest, split="train"):
    rows = [row for row in read_csv(manifest) if (row.get("split") or split) == split]
    if not rows:
        raise ValueError(f"No measurement images for split {split!r}")
    ids = [row.get("image_id", "") for row in rows]
    if (len(set(i.casefold() for i in ids)) != len(ids)
            or any(not i.strip() or i in {".", ".."} or any(c in i for c in '/\\:*?"<>|') for i in ids)):
        raise ValueError("Invalid or repeated image ID")
    return rows


def binary_image(path, shape):
    with Image.open(path) as image:
        values = np.asarray(image)
    if values.shape != shape or not np.isin(values, [0, 1, 255]).all():
        raise ValueError(f"{path}: expected single-channel binary image at the original resolution")
    return values > 0


def measure_image(row, manifest_dir, pred_dir, options, method, sem_report):
    image_path = manifest_dir / row["image_path"]
    iid = row["image_id"]
    mask_path = (pred_dir / f"{iid}.png" if pred_dir else
                 manifest_dir / row["prediction_mask_path"])
    image_sha, mask_sha = sha(image_path), sha(mask_path)
    with Image.open(image_path) as image:
        gray = np.asarray(image.convert("L"), dtype=float) / 255.
    scale, _ = resolve_scale(row, image_sha, sem_report)
    options = options.copy()
    if row.get("bottom_start"):
        options["bottom_start"] = int(row["bottom_start"])
        if not 0 <= options["bottom_start"] <= gray.shape[0]:
            raise ValueError("Per-image bottom_start falls outside the original image")
    roi = binary_image(manifest_dir / row["roi_path"], gray.shape) if row.get("roi_path") else None
    common = dict(image_id=iid, class_name=row.get("class_name") or "unspecified",
                  group_id=row.get("group_id") or "", um_per_px=scale,
                  image_width_px=gray.shape[1], image_height_px=gray.shape[0])
    mask = binary_image(mask_path, gray.shape)
    result = process(gray, mask, scale, options, roi, method)
    if (image_sha, mask_sha) != (sha(image_path), sha(mask_path)):
        raise ValueError("Source image or prediction changed during measurement")
    return gray, result, common, image_sha, mask_sha


def run_geometry(manifest, pred_dir, out_dir, split="train", bottom_start=900, max_seeds=None,
                 *, method="scm", width_quantile=.05, sem_report=None, plots=True):
    manifest = Path(manifest).resolve()
    pred_dir = Path(pred_dir).resolve() if pred_dir else None
    out = Path(out_dir).resolve()
    rows = manifest_rows(manifest, split)
    if pred_dir is None and any(not row.get("prediction_mask_path") for row in rows):
        raise ValueError("Provide --pred-dir or a prediction_mask_path for each image")
    if not 0 <= width_quantile < .5 or bottom_start < 0:
        raise ValueError("Invalid width quantile or footer position")
    options = {**OPTIONS, "bottom_start": bottom_start, "width_quantile": width_quantile}
    report = json.loads(Path(sem_report).read_text(encoding="utf-8-sig")) if sem_report else None
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Choose a new geometry output directory: {out}")
    out.mkdir(parents=True, exist_ok=True)
    config = dict(algorithm_version=ALGORITHM_VERSION, geometry_method=method,
                  manifest_sha256=sha(manifest), manifest=str(manifest), options=options,
                  selection_rule=SELECTION_RULE if method == "scm" else "longest endpoint geodesic on plain skeleton",
                  sem_report_sha256=sha(sem_report) if sem_report else None)
    write_json(out / "geometry_config.json", config)
    summaries, widths, candidates, centerlines = [], [], [], []
    for row in rows:
        image_id = row["image_id"]
        common = dict(image_id=image_id, class_name=row.get("class_name") or "unspecified",
                      group_id=row.get("group_id") or "")
        try:
            gray, result, common, image_digest, mask_digest = measure_image(
                row, manifest.parent, pred_dir, options, method, report)
            local_widths = [
                dict(**common, **value, fiber_id=f"component_{value['component_id']:04d}",
                     point_id=f"component_{value['component_id']:04d}_section_{value['index']:04d}",
                     predicted_um=value["width_um"], boundary_x1=value["x1"], boundary_y1=value["y1"],
                     boundary_x2=value["x2"], boundary_y2=value["y2"])
                for value in result["widths"]
            ]
            local_paths = []
            for index, (length, chord, _) in enumerate(result["paths"]):
                local_paths.append(dict(**common, fiber_id=f"candidate_{index:04d}", selected=index == 0,
                                        arc_length_px=length, chord_length_px=chord,
                                        straightness_D_over_L=min(1., chord / length)))
            axial_points = []
            summary = dict(**common, image_sha256=image_digest, mask_sha256=mask_digest,
                           status="ok" if local_widths or local_paths else "no_valid_candidates",
                           n_width_successes=len(local_widths), candidates=len(local_paths),
                           diameter_scope="image_fiber_population" if method == "scm" else "selected_visible_fiber",
                           diameter_status="ok" if local_widths else "no_valid_sections",
                           crimp_status="ok" if local_paths else "no_valid_path")
            if local_widths:
                values = [value["predicted_um"] for value in local_widths]
                summary.update(mean_apparent_width_um=float(np.mean(values)),
                               median_apparent_width_um=float(np.median(values)))
            if local_paths:
                summary["straightness_D_over_L"] = local_paths[0]["straightness_D_over_L"]
                path = result["paths"][0][2]
                axial_points = [dict(**common, fiber_id="candidate_0000", order=index,
                                     x=float(point[0]), y=float(point[1]),
                                     cumulative_length_um=float(distance * common["um_per_px"]))
                                for index, (point, distance) in enumerate(zip(path, arc_positions(path)))]
            if plots:
                folder = out / "figures" / image_id
                folder.mkdir(parents=True, exist_ok=True)
                render(gray, result, folder / "measurement.png")
                write_json(folder / "result.json", {**config, **summary})
            widths.extend(local_widths)
            candidates.extend(local_paths)
            centerlines.extend(axial_points)
            summaries.append(summary)
        except (ValueError, OSError, KeyError, TypeError) as exc:
            summaries.append(dict(**common, status="failed", reason=str(exc),
                                  diameter_status="failed", crimp_status="failed"))
    table(out / "summary.csv", summaries, (
        "image_id", "class_name", "group_id", "status", "reason", "um_per_px",
        "image_width_px", "image_height_px", "diameter_status", "crimp_status",
        "mean_apparent_width_um", "median_apparent_width_um", "straightness_D_over_L"))
    table(out / "image_status.csv", summaries, ("image_id", "status", "reason"))
    table(out / "automatic_widths.csv", widths, (
        "image_id", "fiber_id", "point_id", "status", "predicted_um",
        "boundary_x1", "boundary_y1", "boundary_x2", "boundary_y2"))
    table(out / "candidates.csv", candidates, (
        "image_id", "fiber_id", "selected", "arc_length_px", "chord_length_px", "straightness_D_over_L"))
    for name in ("centerlines.csv", "landmarks.csv"):
        table(out / name, centerlines, ("image_id", "fiber_id", "order", "x", "y", "cumulative_length_um"))
    print(f"{method}: {sum(row['status'] == 'ok' for row in summaries)}/{len(rows)} images measured")
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--pred-dir")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--split", default="train")
    parser.add_argument("--confirm-scale", action="store_true")
    parser.add_argument("--bottom-start", type=int, default=900)
    parser.add_argument("--max-seeds", type=int, help=argparse.SUPPRESS)  # Legacy CLI spelling.
    parser.add_argument("--width-quantile", type=float, default=.05)
    parser.add_argument("--sem-report")
    parser.add_argument("--method", choices=["scm", "skeleton_edt"], default="scm")
    parser.add_argument("--no-plots", dest="plots", action="store_false")
    arguments = vars(parser.parse_args())
    if not arguments.pop("confirm_scale"):
        parser.error("Confirm the original-image calibration with --confirm-scale")
    run_geometry(**arguments)


if __name__ == "__main__":
    main()
