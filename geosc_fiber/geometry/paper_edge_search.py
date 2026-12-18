"""Find and connect fiber traces entering the four sides of the valid field."""

import math

import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree


# axis is x (0) or y (1); sign points from the edge into the field.
SIDES = (("left", 0, 1), ("right", 0, -1), ("top", 1, 1), ("bottom", 1, -1))
OPPOSITE_SIDES = ({"left", "right"}, {"top", "bottom"})
BROAD_WIDTH_PX = 55
ADJACENT_MIN_SPAN = 0.65
SELECTION_RULE = (
    "Prefer qualified opposite-edge traces, then wide-spanning adjacent-edge traces. "
    "Without a spanning trace, retain the original visible-segment selection unless "
    "an eligible edge trace increases both the visible span and measured path length."
)


def view_bounds(roi):
    """Inclusive x/y bounds of the valid view, in original-image coordinates."""
    rows = np.flatnonzero(roi.any(axis=1))
    columns = np.flatnonzero(roi.any(axis=0))
    if not len(rows) or not len(columns):
        return None
    return int(columns[0]), int(rows[0]), int(columns[-1]), int(rows[-1])


def runs(values):
    changes = np.diff(np.r_[False, values, False].astype(int))
    starts = np.flatnonzero(changes == 1)
    stops = np.flatnonzero(changes == -1)
    return [(start, stop - 1) for start, stop in zip(starts, stops) if stop - start >= 4]


def boundary_seeds(gray, mask, roi, bounds, limit):
    """Generate entry seeds from local image edges and adjacent mask sections."""
    if bounds is None:
        return []
    left, top, right, bottom = bounds
    view = np.s_[top:bottom + 1, left:right + 1]
    local_mask = mask[view]
    height, width = local_mask.shape
    if min(height, width) <= 38 or not local_mask.any():
        return []
    size = np.array([width, height])
    field = gray[view]
    edges = cv2.Canny(cv2.GaussianBlur(np.rint(field * 255).astype("uint8"), (0, 0), 1.2), 35, 95)
    edges[~(ndi.binary_dilation(local_mask, iterations=2) & roi[view])] = 0

    per_side = []
    for side, axis, sign in SIDES:
        along = 1 - axis
        boundary = 0 if sign > 0 else int(size[axis]) - 1
        low = max(0, boundary - 117) if sign < 0 else 0
        high = min(int(size[axis]), boundary + 118) if sign > 0 else int(size[axis])
        band = np.s_[:, low:high] if axis == 0 else np.s_[low:high, :]
        offset = np.zeros(2)
        offset[axis] = low
        lines = cv2.HoughLinesP(edges[band].copy(), 1, np.pi / 360, 21,
                                minLineLength=32, maxLineGap=16)
        cross_sections = local_mask.T if axis == 0 else local_mask
        on_edge = cross_sections[boundary]
        raw = []
        if lines is not None:
            for coordinates in lines[:, 0]:
                first, last = np.asarray(coordinates, float).reshape(2, 2) + offset
                if sign * (last[axis] - first[axis]) < 0:
                    first, last = last, first
                direction = last - first
                length = float(np.linalg.norm(direction))
                direction /= length
                inward = direction[axis] * sign
                if inward < 0.23 or abs(first[axis] - boundary) > 43:
                    continue
                intersection = first + direction * ((boundary - first[axis]) / direction[axis])
                index = int(round(intersection[along]))
                if not 0 <= index < len(on_edge) or not on_edge[max(0, index - 9):index + 10].any():
                    continue
                depths = (33, 65) if length >= 55 else (33,)
                for depth in depths:
                    point = intersection + direction * depth / max(inward, 0.4)
                    raw.append((length - (8 if depth == 65 else 0), point, direction, 0))

        near = runs(cross_sections[boundary + sign * 4])
        deeper = runs(cross_sections[boundary + sign * 38])
        for start, stop in near:
            midpoint = (start + stop) / 2
            entry_width = stop - start + 1
            index = int(round(midpoint))
            if not on_edge[max(0, index - 8):index + 9].any():
                continue
            neighbors = sorted(deeper, key=lambda run: abs(sum(run) / 2 - midpoint))[:3]
            for low_run, high_run in neighbors:
                midpoint_deeper = (low_run + high_run) / 2
                deeper_width = high_run - low_run + 1
                shift = midpoint_deeper - midpoint
                if abs(shift) > 75 or not 0.55 * entry_width <= deeper_width <= 1.75 * entry_width:
                    continue
                point = np.zeros(2)
                point[axis] = boundary + sign * 38
                point[along] = midpoint_deeper
                direction = np.zeros(2)
                direction[axis] = sign * 34
                direction[along] = shift
                direction /= np.linalg.norm(direction)
                raw.append((66 + min(entry_width, 65) / 3, point, direction, deeper_width))

        choices = []
        for strength, point, direction, seed_width in sorted(raw, key=lambda item: -item[0]):
            if np.any(point <= 2) or np.any(point >= size - 3):
                continue
            point = point + [left, top]
            broad = seed_width >= BROAD_WIDTH_PX
            if any((other["seed_width"] >= BROAD_WIDTH_PX) == broad
                   and np.linalg.norm(point - other["origin"]) < 14
                   and direction @ other["tangent"] > 0.993 for other in choices):
                continue
            choices.append(dict(origin=point, tangent=direction, length=min(68, strength),
                                side=side, axis=axis, sign=sign, seed_width=seed_width))
            if len(choices) >= min(58, limit):
                break
        per_side.append(choices)

    # Share the search budget across all four sides, including sparse sides.
    seeds = []
    for index in range(max(map(len, per_side))):
        for choices in per_side:
            if index < len(choices):
                seeds.append(choices[index])
                if len(seeds) == limit:
                    return seeds
    return seeds


def trace_broad(profiles, seed, bounds):
    """Track both outer boundaries on parallel sections of a broad fiber."""
    axis = seed["axis"]
    along = 1 - axis
    sign = seed["sign"]
    transverse = np.zeros(2)
    transverse[along] = 1
    origin = seed["origin"].copy()
    initial_slope = seed["tangent"][along] / seed["tangent"][axis]

    def eligible_sections(point, width):
        intervals = profiles.intervals(point, transverse, half=max(110, 1.25 * width))
        return [section for section in intervals
                if 0.62 * width <= section["width"] <= 1.48 * width
                and abs(section["middle"]) <= max(7, 0.085 * width)
                and section["contrast"] >= 0.022]

    sections = eligible_sections(origin, seed["seed_width"])
    if not sections:
        return None
    first = min(sections, key=lambda section: abs(section["middle"]))
    origin[along] += first["middle"]

    def walk(direction):
        points = [(origin.copy(), first["width"])]
        step = direction * 5
        stop = bounds[axis + 2] + 1 if direction > 0 else bounds[axis] - 1
        missing = 0
        for u in np.arange(origin[axis] + step, stop, step):
            recent = points[-6:]
            start, end = recent[0][0], recent[-1][0]
            slope = initial_slope if len(recent) == 1 else (end[along] - start[along]) / (end[axis] - start[axis])
            slope = np.clip(slope, initial_slope - 0.48, initial_slope + 0.48)
            point = end.copy()
            point[axis] = u
            point[along] += slope * (u - end[axis])
            width = float(np.median([item[1] for item in recent]))
            choices = eligible_sections(point, width)
            if not choices:
                missing += 1
                if missing >= 10:
                    break
                continue
            chosen = min(choices, key=lambda s: abs(s["middle"]) / width + 0.45 * abs(math.log(s["width"] / width)))
            point[along] += chosen["middle"]
            points.append((point, chosen["width"]))
            missing = 0
        return points

    points = walk(-sign)[:0:-1] + walk(sign)
    if len(points) < 20:
        return None
    path = np.array([point for point, _ in points])
    widths = np.array([width for _, width in points]) / math.hypot(1, initial_slope)
    missing_fraction = max(0.0, 1 - len(path) / (1 + np.ptp(path[:, axis]) / 5))
    return dict(path=path, reference_width=widths, source="four_edge_broad_dual_boundary",
                missing_fraction=float(missing_fraction))


def edge_geometry(path, work, roi, bounds, reference_width):
    """Classify short, mask-supported endpoint projections, without extending the path."""
    left, top, right, bottom = bounds
    edges = (left, right, top, bottom)
    band = float(np.clip(0.18 * reference_width, 25, 55))

    def end_support(points):
        tip = points[0]
        index = int(np.argmin([abs(tip[axis] - edge) for (_, axis, _), edge in zip(SIDES, edges)]))
        side, axis, _ = SIDES[index]
        delta = edges[index] - tip[axis]
        if abs(delta) > band:
            return "", None
        if abs(delta) < 1e-6:
            x, y = np.rint(tip).astype(int)
            if left <= x <= right and top <= y <= bottom and roi[y, x] and work[y, x]:
                return side, 0.0
            return "", None
        direction = tip - points[min(5, len(points) - 1)]
        if abs(direction[axis]) < 0.15 or direction[axis] * delta < 0:
            return "", None
        extension = direction * (delta / direction[axis])
        length = float(np.linalg.norm(extension))
        if length > 2 * band:
            return "", None
        sample = np.rint(np.linspace(tip, tip + extension, max(2, round(length) + 1))).astype(int)
        x, y = sample.T
        if np.any((x < left) | (x > right) | (y < top) | (y > bottom)):
            return "", None
        occupied = work[y, x]
        if not roi[y, x].all() or not occupied[-1] or occupied.mean() < 0.8:
            return "", None
        return side, length

    start, start_extension = end_support(path)
    end, end_extension = end_support(path[::-1])
    distinct = {start, end} - {""}
    span_x, span_y = np.ptp(path, axis=0) / np.maximum([right - left, bottom - top], 1)
    span = float(max(span_x, span_y))
    status = "visible_segment"
    if distinct in OPPOSITE_SIDES:
        status = "opposite_edges"
    elif len(distinct) == 2 and span >= ADJACENT_MIN_SPAN:
        status = "two_edges"
    return dict(selection_status=status, start_supported_side=start, end_supported_side=end,
                start_edge_projection_px=start_extension, end_edge_projection_px=end_extension,
                span_x_fraction=float(span_x), span_y_fraction=float(span_y), max_view_span_fraction=span)


def stitch_traces(entrances, limit):
    """Merge opposite-direction traces only across a long, consistent shared run."""
    prepared = []
    for candidate, side in entrances:
        path = candidate["path"]
        tangents = np.gradient(path, axis=0)
        tangents /= np.maximum(np.linalg.norm(tangents, axis=1, keepdims=True), 1e-12)
        prepared.append((candidate, side, tangents, cKDTree(path)))

    merged = []
    for i, (a, side_a, tangent_a, tree) in enumerate(prepared):
        path_a, width_a = a["path"], a["reference_width"]
        for b, side_b, tangent_b, _ in prepared[i + 1:]:
            if side_a == side_b:
                continue
            path_b, width_b = b["path"], b["reference_width"]
            distance, nearest = tree.query(path_b)
            width = np.minimum(width_a[nearest], width_b)
            angle = np.sum(tangent_a[nearest] * tangent_b, axis=1)
            consistent = ((distance <= np.clip(0.20 * width, 2.2, 9))
                          & (angle < -0.96) & (np.abs(np.log(width_a[nearest] / width_b)) < 0.36))
            for first, last in runs(consistent):
                overlap = np.linalg.norm(np.diff(path_b[first:last + 1], axis=0), axis=1).sum()
                if overlap < max(65, 1.2 * float(np.median(width[first:last + 1]))):
                    continue
                k = (first + last) // 2
                j = nearest[k]
                if min(j, k) < 5:
                    continue
                path = np.concatenate([path_a[:j + 1], path_b[k::-1]])
                candidate = dict(path=path, reference_width=np.r_[width_a[:j + 1], width_b[k::-1]],
                                 source="four_edge_overlapping_reverse_traces",
                                 missing_fraction=max(a["missing_fraction"], b["missing_fraction"]),
                                 overlap_px=float(overlap))
                merged.append((candidate, side_a))
    merged.sort(key=lambda item: item[0]["overlap_px"], reverse=True)
    return merged[:limit]
