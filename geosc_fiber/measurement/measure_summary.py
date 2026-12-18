"""Image-level category tables and boxplots for the v3.1 measurement pipeline.

Each image contributes one selected-fiber mean width and one displayed-path D/L.
Cross-sections from the same fiber are never treated as independent observations.
External software/manual values must be real exports with explicit scope/statistic.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import re

import numpy as np


NATIVE = "GeoSC-Fiber"
SCOPE = "selected_visible_fiber"
SCOPE_LABELS = {SCOPE: "Selected visible fiber", "image_fiber_population": "Image fiber population"}
STATISTIC_LABELS = {"path_ratio": "D/L", "mean": "Mean", "median": "Median", "mode": "Mode"}
PLOT_MIN_GROUP_SIZE = 4
PLOT_OUTLIER_IQR_MULTIPLIER = 3.0
PLOT_GROUP_FIELDS = ("class_name", "method", "metric", "measurement_scope", "statistic")
METRICS = {
    "diameter": ("mean_apparent_width_um", "um", "mean"),
    "D_over_L": ("straightness_D_over_L", "ratio", "path_ratio"),
}
EXTERNAL_COLUMNS = ("image_id", "class_name", "method", "metric", "value", "unit",
                    "measurement_scope", "statistic", "source")
VALUE_COLUMNS = (*EXTERNAL_COLUMNS, "group_id", "sample_unit")
STAT_COLUMNS = ("class_name", "method", "metric", "unit", "measurement_scope", "statistic",
                "sample_unit", "n_images", "n_groups", "mean", "std", "median", "q1", "q3",
                "min", "max", "std_definition")
COVERAGE_COLUMNS = ("class_name", "method", "metric", "measurement_scope", "statistic",
                    "n_images_expected", "n_images_measured", "coverage_fraction",
                    "same_context_as_GeoSC", "n_common_with_GeoSC_same_scope",
                    "n_native_failed_images_with_external_value")
PAIR_COLUMNS = ("class_name", "image_id", "metric", "unit", "measurement_scope", "statistic",
                "comparator", "native_value", "comparator_value", "difference_native_minus_comparator",
                "abs_difference", "comparison_kind")


def read_csv(path, required=()):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if missing := set(required) - set(reader.fieldnames or []):
            raise ValueError(f"{path}: missing columns {sorted(missing)}")
        return [dict(row) for row in reader]


def write_csv(path, rows, columns):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: ("" if isinstance(v, (float, np.floating)) and not math.isfinite(v) else v)
                             for k, v in row.items()})


def _positive(value, name):
    try:
        number = float(value)
    except (ValueError, TypeError):
        raise ValueError(f"{name}: expected a finite number") from None
    if not math.isfinite(number):
        raise ValueError(f"{name}: expected a finite number")
    return number


def normalize_value(metric, value, unit):
    """Return the canonical metric/value/unit; never guess a missing physical unit."""
    name = metric.strip().casefold()
    unit = unit.strip().casefold().replace("μ", "u").replace("µ", "u")
    number = _positive(value, metric)
    if name == "diameter":
        if unit == "nm":
            number /= 1000
        elif unit != "um":
            raise ValueError("Diameter unit must be um, μm, µm or nm; pixels need prior calibration")
        if number <= 0:
            raise ValueError("Diameter must be positive")
        return "diameter", number, "um"
    if name == "d_over_l":
        if unit in {"percent", "%"}:
            number /= 100
        elif unit != "ratio":
            raise ValueError("D_over_L unit must be ratio or percent")
        if not 0 < number <= 1:
            raise ValueError("D_over_L must be above 0 and at most 1 after unit conversion")
        return "D_over_L", number, "ratio"
    raise ValueError("metric must be diameter or D_over_L; differential curvature is a different quantity")


def _slug(value):
    text = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", value).strip(" .")[:70] or "unspecified"
    return text + "_" + hashlib.sha256(value.encode("utf-8")).hexdigest()[:8]


def _load_measurements(summary_path, comparison_csv, metrics=METRICS):
    summary = read_csv(summary_path, ("image_id", "class_name", "status",
                                      *(field for field, _, _ in metrics.values())))
    if not summary:
        raise ValueError("summary.csv contains no images")
    images = {}
    values = []
    warnings = []
    for row in summary:
        iid = row["image_id"].strip()
        if not iid or iid in images:
            raise ValueError("summary.csv contains an empty or duplicate image_id")
        row = {**row, "image_id": iid, "class_name": row["class_name"].strip() or "unspecified"}
        images[iid] = row
        if row["status"] != "ok":
            continue
        for metric, (field, unit, statistic) in metrics.items():
            if not row.get(field):
                continue
            _, value, _ = normalize_value(metric, row[field], unit)
            scope = (row.get("diameter_scope") or SCOPE) if metric == "diameter" else SCOPE
            values.append(dict(image_id=iid, class_name=row["class_name"], method=NATIVE,
                               metric=metric, value=value, unit=unit, measurement_scope=scope,
                               statistic=statistic, source=str(summary_path),
                               group_id=row.get("group_id", ""), sample_unit="image"))
    if comparison_csv:
        external = read_csv(comparison_csv, EXTERNAL_COLUMNS)
        seen = set()
        method_names = {}
        for line, row in enumerate(external, start=2):
            # A blank header-only template is valid; partially filled rows are not.
            if not any((value or "").strip() for value in row.values()):
                continue
            row = {k: (v or "").strip() for k, v in row.items()}
            if not all(row.get(k) for k in EXTERNAL_COLUMNS):
                raise ValueError(f"Comparison CSV row {line}: fill all template columns")
            iid = row["image_id"]
            if iid not in images:
                raise ValueError(f"Comparison CSV row {line}: unknown image_id {iid}")
            if row["class_name"] != images[iid]["class_name"]:
                raise ValueError(f"Comparison CSV row {line}: class_name differs from the measurement manifest")
            if row["method"].casefold() == NATIVE.casefold():
                raise ValueError("External method name cannot overwrite native GeoSC-Fiber results")
            row["method"] = method_names.setdefault(row["method"].casefold(), row["method"])
            if row["measurement_scope"] not in {SCOPE, "image_fiber_population"}:
                raise ValueError("measurement_scope must be selected_visible_fiber or image_fiber_population")
            metric, value, unit = normalize_value(row["metric"], row["value"], row["unit"])
            if metric not in metrics:
                raise ValueError(f"Comparison CSV row {line}: {metric} is outside this report's metric scope")
            statistic = row["statistic"].casefold()
            key = (iid, row["method"].casefold(), metric, row["measurement_scope"], statistic)
            if key in seen:
                raise ValueError("Duplicate image/method/metric/scope/statistic: aggregate repeat measurements per image first")
            seen.add(key)
            values.append(dict(image_id=iid, class_name=row["class_name"], method=row["method"],
                               metric=metric, value=value, unit=unit, measurement_scope=row["measurement_scope"],
                               statistic=statistic, source=row["source"], group_id=images[iid].get("group_id", ""),
                               sample_unit="image"))
        if not external:
            warnings.append("Comparison CSV has no data rows; no third-party or manual result was invented.")
    unspecified=sum(row["class_name"]=="unspecified" for row in images.values())
    if unspecified:
        warnings.append(f"{unspecified} images have no supplied class_name; retained as unspecified without guessing categories.")
    return images, values, warnings


def _statistics(values):
    grouped = defaultdict(list)
    for row in values:
        key = tuple(row[k] for k in ("class_name", "method", "metric", "unit", "measurement_scope", "statistic"))
        grouped[key].append(row)
    rows = []
    for key, entries in sorted(grouped.items()):
        data = np.asarray([r["value"] for r in entries], dtype=float)
        row = dict(zip(("class_name", "method", "metric", "unit", "measurement_scope", "statistic"), key))
        row.update(sample_unit="image", n_images=len(data),
                   n_groups=len({r["group_id"] or r["image_id"] for r in entries}),
                   mean=float(data.mean()), std=float(data.std(ddof=1)) if len(data) > 1 else "",
                   median=float(np.median(data)), q1=float(np.quantile(data, .25)), q3=float(np.quantile(data, .75)),
                   min=float(data.min()), max=float(data.max()), std_definition="sample SD, ddof=1; undefined for n=1")
        rows.append(row)
    return rows


def _native_context(values, metric):
    return next(((row["measurement_scope"], row["statistic"]) for row in values
                 if row["method"] == NATIVE and row["metric"] == metric), (SCOPE, METRICS[metric][2]))


def _coverage(images, values, metrics=METRICS):
    contexts = {metric: _native_context(values, metric) for metric in metrics}
    groups = sorted({(r["method"], r["metric"], r["measurement_scope"], r["statistic"]) for r in values}
                    | {(NATIVE, metric, *context) for metric, context in contexts.items()})
    native_by_metric = {metric: {r["image_id"] for r in values if r["method"] == NATIVE and r["metric"] == metric}
                        for metric in metrics}
    rows = []
    for cls in sorted({r["class_name"] for r in images.values()}):
        expected = {iid for iid, r in images.items() if r["class_name"] == cls}
        for method, metric, scope, statistic in groups:
            measured = {r["image_id"] for r in values if (r["class_name"], r["method"], r["metric"],
                        r["measurement_scope"], r["statistic"]) == (cls, method, metric, scope, statistic)}
            native = native_by_metric[metric] & expected
            compatible = (scope, statistic) == contexts[metric]
            rows.append(dict(class_name=cls, method=method, metric=metric, measurement_scope=scope,
                             statistic=statistic, n_images_expected=len(expected), n_images_measured=len(measured),
                             coverage_fraction=len(measured)/len(expected), same_context_as_GeoSC=compatible,
                             n_common_with_GeoSC_same_scope=len(native & measured) if compatible else 0,
                             n_native_failed_images_with_external_value=len(measured-native) if method != NATIVE else 0))
    return rows


def _paired_differences(values):
    native = {(r["image_id"], r["metric"], r["measurement_scope"], r["statistic"]): r
              for r in values if r["method"] == NATIVE}
    paired = []
    for row in values:
        if row["method"] == NATIVE:
            continue
        key = tuple(row[k] for k in ("image_id", "metric", "measurement_scope", "statistic"))
        if key not in native:
            continue
        value = native[key]["value"]
        paired.append(dict(class_name=row["class_name"], image_id=row["image_id"], metric=row["metric"],
                           unit=row["unit"], measurement_scope=row["measurement_scope"], statistic=row["statistic"],
                           comparator=row["method"], native_value=value, comparator_value=row["value"],
                           difference_native_minus_comparator=value-row["value"], abs_difference=abs(value-row["value"]),
                           comparison_kind="paired descriptive difference; comparator is not automatically a ground truth"))
    return paired


def _plotting():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    available = {font.name for font in font_manager.fontManager.ttflist}
    preferred = [name for name in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans") if name in available]
    plt.rcParams.update({"font.family": preferred or ["DejaVu Sans"], "axes.unicode_minus": False,
                         "font.size": 10, "savefig.dpi": 170})
    return plt


def _plot_groups(entries):
    grouped = defaultdict(list)
    for row in entries:
        grouped[tuple(row[field] for field in PLOT_GROUP_FIELDS)].append(row["value"])
    return grouped


def _visible_plot_points(data):
    """Suppress only far-out scatter points, leaving all source values intact."""
    data = np.asarray(data, dtype=float)
    if len(data) < PLOT_MIN_GROUP_SIZE:
        return data
    q1, q3 = np.quantile(data, [.25, .75])
    iqr = q3 - q1
    if iqr <= 0:
        return data
    margin = PLOT_OUTLIER_IQR_MULTIPLIER * iqr
    return data[(data >= q1 - margin) & (data <= q3 + margin)]


def _boxplot(plt, entries, path, metric, class_names, class_totals, descriptive=False):
    native_context = _native_context(entries, metric)
    contexts = {(r["measurement_scope"], r["statistic"]) for r in entries} or {native_context}
    method_groups = {(r["method"], r["measurement_scope"], r["statistic"]) for r in entries}
    if native_context in contexts or descriptive:
        method_groups.add((NATIVE, *native_context))
    methods = sorted(method_groups, key=lambda key: (key[0] != NATIVE, key))
    groups = _plot_groups(entries)
    width = max(6.5, min(30., len(class_names) * max(1.4, .65 * len(methods))))
    fig, ax = plt.subplots(figsize=(width, 6.2))
    colors = plt.get_cmap("tab10")
    group_width = .78
    offsets = np.linspace(-group_width/2, group_width/2, len(methods)) if len(methods)>1 else [0.]
    box_width = group_width/max(1, len(methods))*.7
    display_scale = 100 if metric == "D_over_L" else 1
    handles = []
    has_observations = False
    for method_index, (method, scope, statistic) in enumerate(methods):
        color = colors(method_index % 10)
        for class_index, cls in enumerate(class_names):
            data = np.asarray(groups.get((cls, method, metric, scope, statistic), []), dtype=float)
            shown = _visible_plot_points(data)
            x = class_index + float(offsets[method_index])
            ax.text(x, .98, f"n={len(data)}/{len(shown)}", transform=ax.get_xaxis_transform(),
                    ha="center", va="top", fontsize=7, color=color)
            if len(data) > 1:
                result = ax.boxplot([data * display_scale], positions=[x], widths=box_width, patch_artist=True,
                                    whis=1.5, showfliers=False, manage_ticks=False)
                result["boxes"][0].set(facecolor=color, alpha=.32, edgecolor=color)
                result["medians"][0].set(color=color, linewidth=1.7)
                for part in ("whiskers", "caps"):
                    for artist in result[part]:artist.set(color=color)
            if len(shown):
                has_observations = True
                jitter = np.linspace(-box_width*.22, box_width*.22, len(shown)) if len(shown)>1 else np.array([0.])
                ax.scatter(x+jitter, np.sort(shown) * display_scale, s=17, color=color, alpha=.8, zorder=3)
        label = method
        if descriptive:
            scope_label = SCOPE_LABELS.get(scope, scope.replace("_", " "))
            statistic_label = STATISTIC_LABELS.get(statistic, statistic.replace("_", " "))
            label = f"{method} ({scope_label}, {statistic_label})"
        handles.append(plt.Line2D([], [], marker="s", linestyle="", color=color, label=label, markersize=7))
    ticks = [f"{cls}\nN={class_totals[cls]}" for cls in class_names]
    rotate = len(class_names) > 4
    ax.set_xticks(range(len(class_names)), ticks, rotation=30 if rotate else 0, ha="right" if rotate else "center")
    ax.set_xlim(-.62, len(class_names) - .38)
    selected_mean=contexts=={(SCOPE,"mean")}
    ax.set_ylabel("Selected-fiber mean apparent diameter (μm)" if metric=="diameter" and not descriptive and selected_mean
                  else "Apparent diameter (μm)" if metric=="diameter" else "D/L (%)")
    ax.set_xlabel("Fiber class")
    scope, statistic = sorted(contexts)[0]
    title = ("Descriptive comparison across measurement scopes/statistics" if descriptive
             else "Image-level boxplot | " + SCOPE_LABELS.get(scope,scope.replace("_"," "))
             + " / " + STATISTIC_LABELS.get(statistic,statistic.replace("_"," ")))
    ax.set_title(title, fontsize=11)
    ax.grid(axis="y", alpha=.22)
    ax.margins(y=.18, x=.12)
    if not has_observations:
        ax.set_yticks([])
        ax.text(.5,.5,"No valid observations\nSee coverage.csv for failures and missing measurements.",
                transform=ax.transAxes,ha="center",va="center",fontsize=12)
    elif metric=="D_over_L":
        low, high = ax.get_ylim();ax.set_ylim(max(0, low), max(101, high))
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, -.18),
              ncols=1 if descriptive else min(3, len(methods)), frameon=False, fontsize=8)
    foot = ("N = all images in class (including failures). n = measured / plotted per group.\n"
            "Boxes and 1.5×IQR whiskers use all measured values. Groups with n ≥ 4 and positive IQR\n"
            "hide scatter outside [Q1 − 3×IQR, Q3 + 3×IQR]. Groups with n = 1 show one point.")
    if descriptive:foot += "\nDifferent measurement targets/statistics. Descriptive distributions only."
    if metric=="D_over_L":foot += "\nD/L is dimensionless straightness."
    fig.text(.02, .02, foot, fontsize=8, wrap=True)
    fig.subplots_adjust(left=.1, right=.98, top=.88, bottom=.37 if descriptive or len(methods)>3 else .34)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def _figure_plan(values, out, classes, metrics=METRICS):
    """Enumerate every figure target without changing files or opening a plot."""
    plan = []
    native_contexts = {metric: _native_context(values, metric) for metric in metrics}
    contexts = sorted({(r["metric"], r["measurement_scope"], r["statistic"]) for r in values}
                      | {(metric, *context) for metric, context in native_contexts.items()})
    for metric, scope, statistic in contexts:
        subset = [r for r in values if (r["metric"], r["measurement_scope"], r["statistic"]) == (metric, scope, statistic)]
        primary = (scope, statistic) == native_contexts[metric]
        suffix = metric if primary else f"{metric}_{scope}_{_slug(statistic)}"
        target = out/f"overall_{suffix}_boxplot.png"
        plan.append((subset,target,metric,classes,False))
        for cls in classes:
            target = out/"by_class"/f"{_slug(cls)}_{suffix}_boxplot.png"
            plan.append((subset,target,metric,[cls],False))
    for metric in metrics:
        subset=[r for r in values if r["metric"]==metric]
        if len({(r["measurement_scope"],r["statistic"]) for r in subset})<2:continue
        target=out/f"overall_{metric}_descriptive_cross_scope_boxplot.png"
        plan.append((subset,target,metric,classes,True))
        for cls in classes:
            specific=[r for r in subset if r["class_name"]==cls]
            if len({(r["measurement_scope"],r["statistic"]) for r in specific})<2:continue
            target=out/"by_class"/f"{_slug(cls)}_{metric}_descriptive_cross_scope_boxplot.png"
            plan.append((subset,target,metric,[cls],True))
    return plan


def _plots(values, out, classes, class_totals, metrics=METRICS):
    plt = _plotting()
    paths = []
    for entries,target,metric,class_names,descriptive in _figure_plan(values,out,classes,metrics):
        _boxplot(plt,entries,target,metric,class_names,class_totals,descriptive)
        paths.append(str(target))
    return paths


def build_report(geometry_dir, out_dir=None, comparison_csv=None, *, diameter_only=False):
    geometry_dir=Path(geometry_dir).resolve()
    out=Path(out_dir).resolve() if out_dir else geometry_dir/"category_report"
    source=geometry_dir/"summary.csv"
    comparison=Path(comparison_csv).resolve() if comparison_csv else None
    fixed_targets=[out/name for name in ("image_level_measurements.csv","category_statistics.csv","coverage.csv",
                                         "paired_differences.csv","report.json","README_统计与对比说明.md")]
    # Reject reserved locations before parsing or cleaning them. A normal user
    # import such as out/对比结果.csv and a filled template remain valid inputs.
    plot_root=(out/"figures").resolve()
    table_root=(out/"tables"/"by_class").resolve()
    if comparison and (comparison in {target.resolve() for target in fixed_targets}
                       or comparison.is_relative_to(plot_root) or comparison.is_relative_to(table_root)):
        raise ValueError("Comparison CSV is in a reserved report output location; copy it to a separate input filename")
    comparison_digest=hashlib.sha256(comparison.read_bytes()).hexdigest() if comparison else None
    # Validate all actual input data before replacing any generated report files.
    metrics = {"diameter": METRICS["diameter"]} if diameter_only else METRICS
    images,values,warnings=_load_measurements(source,comparison,metrics)
    class_totals=Counter(row["class_name"] for row in images.values())
    classes=sorted(class_totals)
    table_targets=[]
    for cls in classes:
        prefix=out/"tables"/"by_class"/_slug(cls)
        table_targets.extend([prefix.with_name(prefix.name+"_statistics.csv"),
                              prefix.with_name(prefix.name+"_image_values.csv")])
    figure_targets=[entry[1] for entry in _figure_plan(values,out/"figures",classes,metrics)]
    generated_targets=fixed_targets+table_targets+figure_targets
    if not (out/"comparison_template.csv").exists():generated_targets.append(out/"comparison_template.csv")
    # Full target enumeration is complete before the first write or deletion.
    resolved_targets={target.resolve() for target in generated_targets}
    if any(not target.is_relative_to(out) for target in resolved_targets):
        raise ValueError("Report output resolves outside its output directory")
    if comparison in resolved_targets:
        raise ValueError("Comparison CSV would be overwritten by a generated report output")
    if comparison and hashlib.sha256(comparison.read_bytes()).hexdigest()!=comparison_digest:
        raise ValueError("Comparison input changed while preparing the report")
    statistics=_statistics(values);coverage=_coverage(images,values,metrics);pairs=_paired_differences(values)
    groups = _plot_groups(values)
    plot_counts = []
    for row in coverage:
        key = tuple(row[field] for field in PLOT_GROUP_FIELDS)
        n_plotted = len(_visible_plot_points(groups.get(key, [])))
        n_measured = row["n_images_measured"]
        plot_counts.append(dict(zip(PLOT_GROUP_FIELDS, key), n_images_expected=row["n_images_expected"],
                                n_images_measured=n_measured, n_images_plotted=n_plotted,
                                n_images_hidden=n_measured-n_plotted))
    # Keep an explicit n=0 row for a class/method/context with no successful
    # observations. An absent row must not hide a failed class from its table.
    identity=("class_name","method","metric","measurement_scope","statistic")
    existing={tuple(row[key] for key in identity) for row in statistics}
    for entry in coverage:
        if tuple(entry[key] for key in identity) in existing:
            continue
        statistics.append(dict(**{key:entry[key] for key in identity},unit=METRICS[entry["metric"]][1],
                               sample_unit="image",n_images=0,n_groups=0,mean="",std="",median="",q1="",q3="",min="",max="",
                               std_definition="sample SD, ddof=1; undefined for n=0 or n=1"))
    statistics.sort(key=lambda row:tuple(row[key] for key in identity))
    out.mkdir(parents=True,exist_ok=True)
    # Only remove previously registered generated PNGs within this report's
    # figures directory. Otherwise a rerun without a comparator could leave an
    # old comparison plot looking like part of the current real-data report.
    previous=out/"report.json"
    if previous.is_file():
        try:old=json.loads(previous.read_text(encoding="utf-8"))
        except (ValueError,OSError):old={}
        if not isinstance(old,dict):old={}
        for entry in old.get("generated_figures",[]):
            if not isinstance(entry,str):continue
            target=Path(entry).resolve()
            if target.is_relative_to(plot_root) and target.suffix.lower()==".png" and target.is_file():
                target.unlink()
        for entry in old.get("generated_tables",[]):
            if not isinstance(entry,str):continue
            target=Path(entry).resolve()
            if (target.is_relative_to(table_root) and target.suffix.lower()==".csv" and target.is_file()
                    and target.name.endswith(("_statistics.csv","_image_values.csv"))):
                target.unlink()
    write_csv(out/"image_level_measurements.csv",values,VALUE_COLUMNS)
    write_csv(out/"category_statistics.csv",statistics,STAT_COLUMNS)
    write_csv(out/"coverage.csv",coverage,COVERAGE_COLUMNS)
    write_csv(out/"paired_differences.csv",pairs,PAIR_COLUMNS)
    for cls in classes:
        prefix=out/"tables"/"by_class"/_slug(cls)
        write_csv(prefix.with_name(prefix.name+"_statistics.csv"),[r for r in statistics if r["class_name"]==cls],STAT_COLUMNS)
        write_csv(prefix.with_name(prefix.name+"_image_values.csv"),[r for r in values if r["class_name"]==cls],VALUE_COLUMNS)
    # Never erase a filled template: users may choose it as their import CSV.
    if not (out/"comparison_template.csv").exists():
        write_csv(out/"comparison_template.csv",[],EXTERNAL_COLUMNS)
    paths=_plots(values,out/"figures",classes,class_totals,metrics)
    if comparison and hashlib.sha256(comparison.read_bytes()).hexdigest()!=comparison_digest:
        raise ValueError("Comparison input changed during report generation; report is not complete")
    info=dict(complete=True,geometry_dir=str(geometry_dir),report_dir=str(out),
              summary_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
              comparison_csv=str(comparison) if comparison else None,
              comparison_csv_sha256=comparison_digest,
              sample_unit="image",std_definition="sample SD, ddof=1; blank for n=1",
              curvature_metric=None if diameter_only else "D/L of displayed path; not differential curvature κ",
              expected_images=len(images),native_success_images=sum(r["status"]=="ok" for r in images.values()),
              external_values=sum(r["method"]!=NATIVE for r in values),statistics_rows=len(statistics),
              plot_outlier_rule=dict(iqr_multiplier=PLOT_OUTLIER_IQR_MULTIPLIER,
                                     minimum_group_size=PLOT_MIN_GROUP_SIZE, requires_positive_iqr=True,
                                     display_only=True),
              plot_group_counts=plot_counts,
              generated_figures=paths,generated_tables=[str(path) for path in table_targets],
              generated_outputs=[str(path) for path in generated_targets],warnings=warnings,
              biological_independence_assumed=False,third_party_results_fabricated=False)
    (out/"report.json").write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding="utf-8")
    (out/"README_统计与对比说明.md").write_text(_README,encoding="utf-8")
    print(f"Category measurement report: {out}; images={len(images)}, external values={info['external_values']}")
    return info


_README="""# 类别统计与方法对比

先打开 `category_statistics.csv`（均值、样本标准差、中位数、四分位数）和 `figures` 中的总体箱线图。`figures/by_class` 是每个类别的单独图；`tables/by_class` 是各类单独结果表。CSV为UTF-8带BOM，可以用Excel打开。

完整几何报表中，每张图所选的一段纤维贡献一个平均表观直径和一个D/L。同根同段DiameterJ报表只比较直径。不会将同根纤维的几十个截面当成几十个独立样本。标准差使用ddof=1；只有一张图时标准差留空，箱线图只显示一个点。图上D/L用百分比，CSV中保持0~1；接近1表示更直，不能称为单位1/μm的局部曲率κ。

图下方 `N` 是该类别的总图数，包含测量失败的图。图上 `n` 按“可测数/实画数”标记每组数据。例如 `n=6/5` 表示可测6张，显示5个散点。`n=0/0` 表示该组没有可测值，只有1张时显示单个散点。

箱体的四分位数、中位数和1.5倍IQR的须使用该组全部可测值。散点按类别、方法、指标、测量范围和统计量分别筛选。当一组至少有4个值且IQR大于0时，隐藏低于 `Q1 − 3×IQR` 或高于 `Q3 + 3×IQR` 的散点。隐藏点不会拉长纵轴。类别统计、覆盖率、配对差值和每图测量表仍使用全部可测值。`report.json` 的 `plot_group_counts` 记录每组可测、实画和隐藏数。

表中同时记录图像数 `n_images` 和标本组数 `n_groups`。重复标本的图像可能相关。

## 导入DiameterJ、人工测量或其他真实结果

复制 `comparison_template.csv` 后填写真实值，每个image_id/方法/指标/测量对象/统计量只能一行。先在外部将同一图的重复测量汇总；不要把一个类别的总体均值复制到多张图，也不要将同一根的各截面逐行当独立图像。没有真实数据时模板保持表头，程序不会造出对比方法的分布。

| 列 | 填写内容 |
|---|---|
| image_id | 与geometry/summary.csv完全一致 |
| class_name | 与该图原始类别完全一致 |
| method | DiameterJ、Manual或实际方法名；不能写GeoSC-Fiber覆盖本方法 |
| metric | diameter 或 D_over_L |
| value | 该图的真实数值 |
| unit | diameter用um/μm/µm/nm；D_over_L用ratio或percent；不能直接用px |
| measurement_scope | selected_visible_fiber：同一选中可见纤维；image_fiber_population：整图纤维总体 |
| statistic | 直径mean/median/mode等实际统计量；单段D/L用path_ratio |
| source | 实际导出文件名、测量记录或可追溯来源 |

DiameterJ若输出整图总体均值，应填image_fiber_population和mean；若输出众数填mode，不能把mode冒充mean。不要将原软件没有输出的D/L填成0或1。人工结果若只测所选纤维，填selected_visible_fiber；若不是同一根，不能冒充已配对。

使用同一统计入口重新汇总即可加入对比图：

```cmd
python -m geosc_fiber.measurement.measure_summary --geometry-dir "你的测量结果\\geometry" --comparison-csv "你的真实对比结果.csv"
```

同测量对象、同统计量在主箱线图中比较；不同口径另存名称含descriptive_cross_scope的联合图，并在图中明确标注，属于描述性分布比较，不能声称是同根同位置测量精度。`paired_differences.csv`只对同口径、同image_id的共同样本计算差值，不自动把方法名为Manual的数据认定为真值。请另行核对物理纤维和测量位置是否一致。

`coverage.csv`保留全部预期图像数、每方法可用数、同口径共同图像数和本方法失败但外部有值的图数。箱线图使用各方法实际可用值，样本量可能不同；正式配对误差评价应另外固定共同样本并报告失败覆盖，不能用箱线图取代配对验证。
"""


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry-dir",required=True)
    parser.add_argument("--out-dir")
    parser.add_argument("--comparison-csv")
    args=parser.parse_args()
    try:build_report(args.geometry_dir,args.out_dir,args.comparison_csv)
    except (ValueError,OSError,KeyError) as exc:parser.exit(2,f"Measurement summary stopped: {exc}\n")


if __name__=="__main__":main()
