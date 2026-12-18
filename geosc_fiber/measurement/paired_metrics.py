"""Compute image-level and pooled errors from matched manual reference objects."""

from collections import defaultdict
from itertools import pairwise
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..geometry.paper_geometry import read_csv, table
from ..geometry.manuscript_paths import arc_positions

DIAMETER = "diameter"
CRIMP = "crimp_D_over_L"
METRICS = (DIAMETER, CRIMP)
UNITS = {DIAMETER: "um", CRIMP: "ratio"}
SECTION_FIELDS = ("image_id", "fiber_id", "section_id", "x1", "y1", "x2", "y2")
PATH_FIELDS = ("image_id", "fiber_id", "path_id", "order", "x", "y")
TOLERANCES = dict(section_px=6., angle_deg=20., endpoint_px=8., path_px=6.)


def reference_rows(path, fields, images):
    for index, raw in enumerate(read_csv(path), 2):
        if not any(value for key, value in raw.items() if key):
            continue
        if any(not (raw.get(key) or "").strip() for key in fields):
            raise ValueError(f"{path}:{index}: fill columns {', '.join(fields)}")
        row = {key: raw[key].strip() for key in fields}
        image_id = row["image_id"]
        if image_id not in images:
            raise ValueError(f"{path}:{index}: unknown image_id {image_id}")
        yield row


def coordinates(row, fields, extent):
    xy = np.array([float(row[key]) for key in fields]).reshape(-1, 2)
    if not np.isfinite(xy).all() or np.any(xy < 0) or np.any(xy > np.asarray(extent) - 1):
        raise ValueError(f"{row['image_id']}: reference coordinates outside the native raster")
    return xy


def load_references(images, sections_csv, paths_csv):
    references = {metric: defaultdict(dict) for metric in METRICS}
    if sections_csv:
        for row in reference_rows(sections_csv, SECTION_FIELDS, images):
            image_id = row["image_id"]
            key = row["fiber_id"], row["section_id"]
            sections = references[DIAMETER][image_id]
            line = coordinates(row, SECTION_FIELDS[3:], images[image_id]["size"])
            if key in sections or np.array_equal(line[0], line[1]):
                raise ValueError(f"{image_id} {key}: duplicate section or coincident endpoints")
            sections[key] = line
        if not references[DIAMETER]:
            raise ValueError("No manual section annotations in the supplied CSV")
    if paths_csv:
        vertices = defaultdict(dict)
        for row in reference_rows(paths_csv, PATH_FIELDS, images):
            image_id = row["image_id"]
            key = image_id, row["fiber_id"], row["path_id"]
            order = int(row["order"])
            if order < 0 or order in vertices[key]:
                raise ValueError(f"{key}: duplicate or negative vertex order")
            vertices[key][order] = coordinates(row, ("x", "y"), images[image_id]["size"])[0]
        for (image_id, fiber_id, path_id), ordered in vertices.items():
            positions = sorted(ordered)
            if any(b != a + 1 for a, b in pairwise(positions)):
                raise ValueError(f"{image_id} {path_id}: vertex orders must be consecutive")
            path = np.asarray([ordered[index] for index in positions])
            path = path[np.r_[True, np.any(np.diff(path, axis=0) != 0, axis=1)]]
            if len(path) < 2 or np.array_equal(path[0], path[-1]):
                raise ValueError(f"{image_id} {path_id}: path must have distinct endpoints")
            references[CRIMP][image_id][fiber_id, path_id] = path
        if not references[CRIMP]:
            raise ValueError("No manual path annotations in the supplied CSV")
    return references


def paired_sections(manual, automatic, limits):
    """Associate automatic sections once using midpoint location and direction."""
    if not manual or not automatic:
        return {}
    points = np.asarray([line for _, line in automatic])
    reference = np.asarray(list(manual.values()))
    distances = np.linalg.norm(reference.mean(1)[:, None] - points.mean(1)[None, :], axis=2)
    first = reference[:, 1] - reference[:, 0]
    second = points[:, 1] - points[:, 0]
    cosine = abs(first @ second.T) / (np.linalg.norm(first, axis=1)[:, None] * np.linalg.norm(second, axis=1))
    angles = np.degrees(np.arccos(np.clip(cosine, 0, 1)))
    eligible = (distances <= limits["section_px"]) & (angles <= limits["angle_deg"])
    n, m = distances.shape
    penalty = 2 * n + 1  # Prioritize number of admissible pairs, then geometric distance.
    costs = np.full((n, m + n), penalty, dtype=float)
    score = distances / limits["section_px"] + angles / limits["angle_deg"]
    costs[:, :m] = np.where(eligible, score, 2 * penalty)
    rows, columns = linear_sum_assignment(costs)
    keys = list(manual)
    return {keys[i]: (automatic[j], float(distances[i, j]), float(angles[i, j]))
            for i, j in zip(rows, columns) if j < m and eligible[i, j]}


def chord_ratio(path):
    chord = np.linalg.norm(path[-1] - path[0])
    return float(min(1., chord / arc_positions(path)[-1]))


def resample(path):
    arc = arc_positions(path)
    queries = np.linspace(0, arc[-1], 101)
    return np.column_stack([np.interp(queries, arc, axis) for axis in path.T])


def path_match(manual, automatic, limits):
    reference, selected = resample(manual), resample(automatic)
    eligible = []
    for curve in (selected, selected[::-1]):
        separation = np.linalg.norm(reference - curve, axis=1)
        endpoint = float(max(separation[0], separation[-1]))
        shape = float(np.quantile(separation, .95))
        if endpoint <= limits["endpoint_px"] and shape <= limits["path_px"]:
            eligible.append((max(endpoint / limits["endpoint_px"], shape / limits["path_px"]), endpoint, shape))
    return min(eligible) if eligible else None


def read_automatic(folder):
    folder = Path(folder)
    summary = {row["image_id"]: row for row in read_csv(folder / "summary.csv")}
    widths, paths = defaultdict(list), defaultdict(list)
    for row in read_csv(folder / "automatic_widths.csv"):
        if row["status"] == "ok":
            xy = np.array([float(row[key]) for key in ("boundary_x1", "boundary_y1", "boundary_x2", "boundary_y2")])
            widths[row["image_id"]].append((row["point_id"], xy.reshape(2, 2)))
    for row in read_csv(folder / "centerlines.csv"):
        paths[row["image_id"]].append((int(row["order"]), (float(row["x"]), float(row["y"]))))
    return summary, widths, {key: np.asarray([xy for _, xy in sorted(values)]) for key, values in paths.items()}


def evaluate_method(method, folder, images, references, limits):
    summary, widths, paths = read_automatic(folder)
    pairs, per_image = [], []
    for image_id, image in images.items():
        row = summary[image_id]
        common = dict(method=method, image_id=image_id, class_name=image["class_name"], group_id=image["group_id"])
        scale = image["scale"]
        sections = references[DIAMETER].get(image_id, {})
        lines = widths.get(image_id, [])
        path = paths.get(image_id)
        manual_paths = references[CRIMP].get(image_id, {})
        matches = paired_sections(sections, lines, limits)
        matching_paths = {}
        if path is not None:
            for key, line in manual_paths.items():
                match = path_match(line, path, limits)
                if match is not None:
                    matching_paths[key] = match
        selected = min(matching_paths, key=lambda key: (matching_paths[key], key)) if matching_paths else None

        diameter_rows, crimp_rows = [], []
        for key, line in sections.items():
            reference_value = float(np.linalg.norm(line[1] - line[0]) * scale)
            record = pair_row(common, DIAMETER, key, reference_value, row)
            if key in matches:
                (point_id, prediction), distance, angle = matches[key]
                auto_value = float(np.linalg.norm(prediction[1] - prediction[0]) * scale)
                complete_pair(record, auto_value, point_id, distance_px=distance, angle_deg=angle)
                record.update(endpoint_columns("automatic", prediction))
            record.update(endpoint_columns("manual", line))
            diameter_rows.append(record)

        for key, line in manual_paths.items():
            record = pair_row(common, CRIMP, key, chord_ratio(line), row)
            if key == selected:
                _, endpoint, shape = matching_paths[key]
                complete_pair(record, chord_ratio(path), "candidate_0000", distance_px=endpoint, path_p95_px=shape)
                record.update(endpoint_columns("automatic", path))
            elif key in matching_paths:
                record["status"] = "selected_path_matched_another_reference"
            record.update(endpoint_columns("manual", line))
            crimp_rows.append(record)

        for metric, records, count in ((DIAMETER, diameter_rows, len(lines)), (CRIMP, crimp_rows, int(path is not None))):
            pairs.extend(records)
            per_image.append(dict(**common, metric=metric, unit=UNITS[metric], n_automatic=count,
                                  measurement_status=row["diameter_status" if metric == DIAMETER else "crimp_status"],
                                  measurement_reason=row.get("reason") or "", **error_metrics(records)))
    return pairs, per_image


def pair_row(common, metric, key, reference_value, geometry):
    state = geometry["diameter_status" if metric == DIAMETER else "crimp_status"]
    return dict(**common, metric=metric, unit=UNITS[metric], fiber_id=key[0], reference_id=key[1],
                status="unmatched" if state == "ok" else state, manual=reference_value)


def endpoint_columns(prefix, path):
    return dict(zip((f"{prefix}_x1", f"{prefix}_y1", f"{prefix}_x2", f"{prefix}_y2"),
                    path[[0, -1]].ravel().tolist()))


def complete_pair(record, value, automatic_id, **diagnostics):
    error = value - record["manual"]
    record.update(status="matched", automatic_id=automatic_id, automatic=value, signed_error=error,
                  absolute_error=abs(error), squared_error=error * error,
                  absolute_percentage_error=100 * abs(error) / record["manual"], **diagnostics)


def error_metrics(rows):
    matched = [row for row in rows if row["status"] == "matched"]
    count = len(matched)
    stats = dict(n_reference=len(rows), n_matched=count,
                 match_rate=count / len(rows) if rows else None,
                 n_reference_images=len({row["image_id"] for row in rows}),
                 n_matched_images=len({row["image_id"] for row in matched}),
                 mae=None, rmse=None, mape_pct=None, msd=None)
    if count:
        stats.update(mae=float(np.mean([row["absolute_error"] for row in matched])),
                     rmse=float(np.sqrt(np.mean([row["squared_error"] for row in matched]))),
                     mape_pct=float(np.mean([row["absolute_percentage_error"] for row in matched])),
                     msd=float(np.mean([row["signed_error"] for row in matched])))
    return stats


def image_stat_pairs(records, statistic):
    by_image = defaultdict(list)
    for row in records:
        by_image[row["image_id"]].append(row)
    output = []
    reduce = np.mean if statistic == "mean" else np.median
    # Form one pair per image over the same matched sections on both sides.
    for image_id, rows in by_image.items():
        matched = [row for row in rows if row["status"] == "matched"]
        record = dict(image_id=image_id, status="unmatched")
        if matched:
            record["manual"] = float(reduce([row["manual"] for row in matched]))
            value = float(reduce([row["automatic"] for row in matched]))
            complete_pair(record, value, statistic)
        output.append(record)
    return output


def reports(out, pairs, per_image, methods):
    pair_fields = ("method", "image_id", "class_name", "group_id", "metric", "unit",
                   "fiber_id", "reference_id", "status", "manual", "automatic", "signed_error",
                   "absolute_error", "squared_error", "absolute_percentage_error")
    metric_fields = ("n_reference", "n_matched", "match_rate", "n_reference_images",
                     "n_matched_images", "mae", "rmse", "mape_pct", "msd")
    table(out / "individual_pairs.csv", pairs, pair_fields)
    table(out / "per_image_metrics.csv", per_image,
          ("method", "image_id", "class_name", "group_id", "metric", "unit", "measurement_status",
           "measurement_reason", "n_automatic", *metric_fields))
    grouped = defaultdict(list)
    success = defaultdict(set)
    for row in pairs:
        key = row["image_id"], row["fiber_id"], row["reference_id"]
        grouped[row["method"], row["metric"]].append((key, row))
        if row["status"] == "matched":
            success[row["method"], row["metric"]].add(key)
    combined, common = [], []
    for metric in METRICS:
        shared = set.intersection(*(success[method, metric] for method in methods))
        for method in methods:
            entries = grouped[method, metric]
            rows = [row for _, row in entries]
            matching = [row for key, row in entries if key in shared]
            meta = dict(method=method, quantity=metric, unit=UNITS[metric], aggregation="individual_pairs")
            combined.append(dict(**meta, **error_metrics(rows)))
            common.append(dict(**meta, **error_metrics(matching)))
            if metric == DIAMETER:
                for statistic in ("mean", "median"):
                    image_meta = {**meta, "aggregation": f"image_{statistic}_from_paired_sections"}
                    combined.append(dict(**image_meta, **error_metrics(image_stat_pairs(rows, statistic))))
                    common.append(dict(**image_meta, **error_metrics(image_stat_pairs(matching, statistic))))
    fields = ("method", "quantity", "unit", "aggregation", *metric_fields)
    table(out / "table7_overall.csv", combined, fields)
    table(out / "table7_common_pairs.csv", common, fields)
