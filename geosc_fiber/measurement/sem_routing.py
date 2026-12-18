"""Inspect original SEM images, export calibration and select pseudo-label settings."""
import argparse
import csv
import json
import math
from pathlib import Path

from PIL import Image, ImageDraw

try:
    from ..shared import read_manifest, sha, write_csv, write_json
except ImportError:
    from shared import read_manifest, sha, write_csv, write_json


ROUTED_RULE_VERSION = "sem_scale_routed_all_bgmean_v2"


def route_for_label(label_um):
    return {"long_edge": 672 if label_um == 500 else 448,
            "threshold_mode": "background_patch_mean"}


def _positive_number(raw, field, image_id):
    try:
        value = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{image_id}: invalid {field}") from exc
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{image_id}: {field} must be positive and finite")
    return value


def _manual_scales(path, known_ids):
    if not path:
        return {}
    overrides = {}
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"image_id", "label_um"}.issubset(reader.fieldnames or []):
            raise ValueError("SEM manual CSV requires image_id,label_um and optionally bar_length_px")
        for row in reader:
            iid = (row["image_id"] or "").strip()
            if iid not in known_ids or iid in overrides:
                raise ValueError(f"Unknown or repeated SEM manual image_id: {iid}")
            label = _positive_number(row["label_um"], "label_um", iid)
            raw_length = (row.get("bar_length_px") or "").strip()
            length = _positive_number(raw_length, "bar_length_px", iid) if raw_length else None
            overrides[iid] = dict(status="recognized", source="manual", label_um=label,
                                  bar_length_px=length, um_per_px=label / length if length else None,
                                  bar_points_px=None, label_box_px=None,
                                  reason="manual_calibration" if length else "manual_label_only")
    return overrides


def _draw_evidence(image, row, path):
    try:
        from ..visualization import font
    except ImportError:
        from visualization import font

    annotated = image.convert("RGB")
    draw = ImageDraw.Draw(annotated)
    points = row.get("bar_points_px")
    box = row.get("label_box_px")
    if points:
        draw.line([tuple(point) for point in points], fill="#35e67b", width=3)
        for x, y in points:
            draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill="#35e67b")
    if box:
        draw.rectangle(tuple(box), outline="#ffd543", width=2)
    if row["label_um"] is None:
        summary = f'REVIEW | {row["reason"]}'
    else:
        pitch = f'{row["um_per_px"]:.6g} um/px' if row["um_per_px"] else "no calibration"
        summary = f'{row["source"]} | {row["label_um"]:g} um | {pitch} | DINO {row["long_edge"]}'
    draw.text((12, 12), summary, font=font(19), fill="white", stroke_width=2, stroke_fill="black")
    path.parent.mkdir(parents=True, exist_ok=True)
    annotated.save(path)


def inspect_routes(manifest, output_dir, split, settings, draw=False):
    """Read original image pixels only. Create a traceable routing plan and a CSV audit."""
    try:
        from .sem_scale import recognize_scale
    except ImportError:
        from sem_scale import recognize_scale

    all_rows = read_manifest(manifest)
    rows = [row for row in all_rows if split == "all" or row["split"] == split]
    if not rows:
        raise ValueError(f"No {split} images to inspect for SEM scales")
    overrides = _manual_scales(settings.get("manual_csv"), {row["image_id"] for row in all_rows})
    directory = Path(output_dir)
    report = directory / f"sem_scales_{split}.json"
    records = []
    for row in rows:
        iid = row["image_id"]
        with Image.open(row["image_path"]) as image:
            if iid in overrides:
                result = dict(overrides[iid])
            else:
                result = {"source": "auto", **recognize_scale(image)}
            route = route_for_label(result["label_um"]) if result["status"] == "recognized" else {
                "long_edge": None, "threshold_mode": None,
            }
            record = dict(image_id=iid, split=row["split"], image_sha256=sha(row["image_path"]), **result, **route)
            records.append(record)
            if draw:
                _draw_evidence(image, record, directory / "scale_overlays" / (iid + ".png"))
    metadata = dict(rule_version=ROUTED_RULE_VERSION, manifest_sha256=sha(manifest), split=split,
                    manual_csv_sha256=sha(settings["manual_csv"]) if settings.get("manual_csv") else None,
                    rows=records)
    write_json(report, metadata)
    fields = ("image_id", "split", "status", "source", "label_um", "bar_length_px", "um_per_px",
              "bar_points_px", "label_box_px", "long_edge", "threshold_mode", "reason", "image_sha256")
    write_csv(report.with_suffix(".csv"), [{key: row.get(key) for key in fields} for row in records])
    review = sum(row["status"] != "recognized" for row in records)
    print(f"SEM scales {split}: recognized={len(records) - review}, review={review}; {report.with_suffix('.csv')}", flush=True)
    return report


def load_routes(manifest, features_dir, split, rows, settings, report=None):
    """Require a matching and complete routing plan before using feature or pseudo caches."""
    directory = Path(features_dir)
    reports = [report] if report else [directory / f"sem_scales_{name}.json"
                                       for name in dict.fromkeys((split, "all"))]
    manifest_sha = sha(manifest)
    manual_sha = sha(settings["manual_csv"]) if settings.get("manual_csv") else None
    existing = [path for path in reports if path.is_file()]
    if not existing:
        raise ValueError("Missing SEM routing report; run features with the routed config first")
    for report in existing:
        data = json.loads(report.read_text(encoding="utf-8"))
        if (data.get("rule_version") == ROUTED_RULE_VERSION and data.get("manifest_sha256") == manifest_sha
                and data.get("manual_csv_sha256") == manual_sha and data.get("split") in {split, "all"}):
            break
    else:
        raise ValueError("SEM routing report does not match configuration; rerun features")
    indexed = {row["image_id"]: row for row in data["rows"]}
    routes = {row["image_id"]: indexed.get(row["image_id"]) for row in rows}
    pending = [iid for iid, route in routes.items() if not route or route["status"] != "recognized"]
    if pending:
        raise ValueError(f"SEM scale needs review for {len(pending)} images ({', '.join(pending[:6])}). "
                         f"Inspect {report.with_suffix('.csv')} and supply manual_csv before continuing.")
    for row in rows:
        iid = row["image_id"]
        route = routes[iid]
        policy = route_for_label(_positive_number(route["label_um"], "label_um", iid))
        if (route["split"] != row["split"] or route["image_sha256"] != sha(row["image_path"])
                or any(route[key] != value for key, value in policy.items())):
            raise ValueError(f'{iid}: stale or invalid SEM route; rerun features')
    return routes, report


def main():
    try:
        from ..run import config_load
    except ImportError:
        from run import config_load
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--split", choices=("train", "test", "all"), default="train")
    parser.add_argument("--draw", action="store_true")
    args = parser.parse_args()
    config = config_load(args.config)
    inspect_routes(config["manifest"], args.out_dir, args.split, config.get("sem_scale", {}), args.draw)


if __name__ == "__main__":
    main()
