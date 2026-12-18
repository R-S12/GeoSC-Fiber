"""Scale-calibrated morphology measurement from manuscript §2.5."""

import math

import numpy as np
from scipy import ndimage as ndi
from PIL import Image, ImageDraw

from .manuscript_paths import arc_positions, skeleton_baseline_paths, visible_paths

ALGORITHM_VERSION = "manuscript_scm_pca_quantile_skeleton_v1"
SELECTION_RULE = "longest reconstructed visible skeleton path by arc length"
OPTIONS = {
    "bottom_start": 900,
    "min_component_area_px": 40,
    "axial_trim_fraction": .10,
    "width_quantile": .05,
    "section_half_thickness_px": .75,
    "sections_per_component": 40,
    "min_section_pixels": 3,
    "min_skeleton_segment_px": 4.,
    "min_path_length_px": 10.,
    "junction_profile_px": 8.,
    "max_junction_gap_px": 6.,
    "minimum_direction_cosine": .65,
    "maximum_log_width_ratio": .70,
    "maximum_gray_difference": .25,
    "junction_match_margin": .15,
}


def resolve_scale(row, image_sha, report=None):
    """Resolve isotropic micrometres per native pixel, optionally using a saved report."""
    def positive(value):
        try:
            number = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError("SEM calibration must be finite and positive") from exc
        if not math.isfinite(number) or number <= 0:
            raise ValueError("SEM calibration must be finite and positive")
        return number

    if report is not None:
        records = [record for record in report["rows"] if record.get("image_sha256") == image_sha]
        if not records:
            raise ValueError("No SEM calibration matches the original image SHA256")
        if any(rec.get("status") != "recognized" or rec.get("source") not in {"auto", "manual"}
               for rec in records):
            raise ValueError("SEM calibration still needs review")
        fields = ("sem_label_um", "sem_bar_length_px", "um_per_px")
        triples = {tuple(positive(record.get(key)) for key in ("label_um", "bar_length_px", "um_per_px"))
                   for record in records}
        if len(triples) != 1:
            raise ValueError("Conflicting calibrations for the same original image")
        label, span, scale = triples.pop()
        if not math.isclose(scale, label / span, rel_tol=1e-9):
            raise ValueError("SEM report scale differs from label_um/bar_length_px")
        for field, value in zip(fields, (label, span, scale)):
            if row.get(field) and not math.isclose(positive(row[field]), value, rel_tol=1e-9):
                raise ValueError("Measurement manifest conflicts with saved SEM calibration")
        return scale, dict(sem_label_um=label, sem_bar_length_px=span)
    scale = positive(row.get("um_per_px"))
    label, span = row.get("sem_label_um"), row.get("sem_bar_length_px")
    if bool(label) != bool(span):
        raise ValueError("Supply both SEM bar label and pixel length")
    if label and not math.isclose(scale, positive(label) / positive(span), rel_tol=1e-9):
        raise ValueError("SEM calibration differs from label_um/bar_length_px")
    return scale, dict(sem_label_um=label, sem_bar_length_px=span)


def section_record(index, center, normal, low, high, scale, component):
    endpoints = center + np.array([low, high])[:, None] * normal
    (x1, y1), (x2, y2) = endpoints.tolist()
    midpoint = endpoints.mean(axis=0)
    return dict(index=index, component_id=component, status="ok",
                x1=x1, y1=y1, x2=x2, y2=y2,
                x=float(midpoint[0]), y=float(midpoint[1]),
                nx=float(normal[0]), ny=float(normal[1]),
                width_px=float(high - low), width_um=float((high - low) * scale))


def pca_sections(xy, scale, options, component):
    center = xy.mean(axis=0)
    centered = xy - center
    _, vectors = np.linalg.eigh(centered.T @ centered)
    axis = vectors[:, -1]
    if axis[np.argmax(np.abs(axis))] < 0:
        axis = -axis
    normal = np.array([-axis[1], axis[0]])
    along = centered @ axis
    transverse = centered @ normal
    order = np.argsort(along)
    along, transverse = along[order], transverse[order]
    trim = (along[-1] - along[0]) * options["axial_trim_fraction"]
    start, stop = along[0] + trim, along[-1] - trim
    thickness = options["section_half_thickness_px"]
    count = min(options["sections_per_component"], max(1, int((stop - start) / (2 * thickness)) + 1))
    positions = np.linspace(start, stop, count) if count > 1 else [(start + stop) / 2]
    zeta = options["width_quantile"]
    widths = []
    for index, position in enumerate(positions):
        left = along.searchsorted(position - thickness)
        right = along.searchsorted(position + thickness, side="right")
        if right - left < options["min_section_pixels"]:
            continue
        low, high = np.quantile(transverse[left:right], [zeta, 1 - zeta])
        if high > low:
            widths.append(section_record(index, center + position * axis, normal, low, high, scale, component))
    return widths


def edt_sections(mask, path, scale, options):
    if path is None:
        return []
    distance = ndi.distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]
    lengths = arc_positions(path)
    trim = lengths[-1] * options["axial_trim_fraction"]
    count = options["sections_per_component"]
    points = np.unique(np.searchsorted(lengths, np.linspace(trim, lengths[-1] - trim, count)))
    widths = []
    for index in points:
        x, y = path[index].astype(int)
        tangent = path[min(index + 3, len(path) - 1)] - path[max(index - 3, 0)]
        norm = np.linalg.norm(tangent)
        if norm == 0:
            continue
        normal = np.array([-tangent[1], tangent[0]]) / norm
        radius = distance[y, x]
        widths.append(section_record(int(index), path[index], normal, -radius, radius, scale, 1))
    return widths


def process(gray, mask, scale, options=None, roi=None, method="scm"):
    options = {**OPTIONS, **(options or {})}
    gray, mask = np.asarray(gray), np.asarray(mask)
    if gray.ndim != 2 or gray.shape != mask.shape or not gray.size or not np.isfinite(gray).all():
        raise ValueError("Expected matching native grayscale image and binary mask")
    if not np.isin(mask, [0, 1, 255]).all():
        raise ValueError("Expected a binary prediction mask")
    if np.issubdtype(gray.dtype, np.integer) or gray.max() > 1:
        gray = gray.astype(float) / 255
    if gray.min() < 0 or gray.max() > 1 or not math.isfinite(scale) or scale <= 0:
        raise ValueError("Expected grayscale in [0,1] and finite positive um_per_px")
    roi = np.ones_like(mask, dtype=bool) if roi is None else np.asarray(roi, dtype=bool).copy()
    if roi.shape != mask.shape:
        raise ValueError("ROI differs from native image resolution")
    if options["bottom_start"] > 0:
        roi[options["bottom_start"]:] = False
    mask = mask.astype(bool) & roi
    labels, _ = ndi.label(mask, structure=np.ones((3, 3), dtype=bool))
    areas = np.bincount(labels.ravel())
    keep = areas >= options["min_component_area_px"]
    keep[0] = False
    work = keep[labels]
    if method == "scm":
        paths = visible_paths(work, gray, options)
        widths = []
        for index, box in enumerate(ndi.find_objects(labels), 1):
            if keep[index]:
                xy = np.argwhere(labels[box] == index)[:, ::-1] + [box[1].start, box[0].start]
                widths.extend(pca_sections(xy, scale, options, index))
    elif method == "skeleton_edt":
        paths = skeleton_baseline_paths(work, options["min_path_length_px"])
        widths = edt_sections(work, paths[0][2] if paths else None, scale, options)
    else:
        raise ValueError(f"Unknown measurement method {method}")
    return dict(widths=widths, paths=paths, work=work, roi=roi)


def render(gray, result, path):
    image = Image.fromarray(np.round(gray * 255).astype("uint8")).convert("RGB")
    draw = ImageDraw.Draw(image)
    for width in result["widths"]:
        draw.line((width["x1"], width["y1"], width["x2"], width["y2"]), fill="#67f56a")
    if result["paths"]:
        points = [tuple(point) for point in result["paths"][0][2]]
        draw.line(points, fill="#ff4242", width=2)
        draw.line((points[0], points[-1]), fill="#42e5ff", width=2)
    image.save(path)


def main():
    from .paper_geometry import main as run
    run()


if __name__ == "__main__":
    main()
