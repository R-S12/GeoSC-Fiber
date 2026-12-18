"""Prepare train/evaluation manifests without interpreting folder names as labels.

The legacy --images-root route assigns matched manual references to test and
other raw images to train. The explicit --train-images-root/--test-images-root
route validates already separated data and preserves directory membership.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile

import numpy as np
from PIL import Image, ImageDraw

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
MASK_EXTENSIONS = {".png", ".bmp", ".tif", ".tiff"}
FIELDS = ["image_id", "image_path", "mask_path", "class_name", "group_id", "split",
          "um_per_px", "width", "height", "roi_path", "group_source", "group_verified",
          "scale_verified", "annotation_source", "annotation_provenance", "pixel_sha256",
          "file_sha256", "notes"]
DERIVED_DIRECTORY_WORDS = ("outputs", "output_", "_outputs", "results", "_results", "已训练", "可视化", "预测结果")
DERIVED_STEM_WORDS = ("_overlay", "_segmentation", "segmentation_mask", "pseudo_foreground",
                      "pseudo_mask", "pseudo_overlay", "probability", "confusion", "_contour")


def read_csv(path):
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows, fields=None):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    if fields is None:
        fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader(); writer.writerows(rows)


def file_digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def is_within(path, parent):
    try:
        Path(path).resolve().relative_to(Path(parent).resolve())
        return True
    except ValueError:
        return False


def derived(path, root, directory_only=False):
    relative = Path(path).relative_to(root)
    dirs = relative.parts[:-1]
    if any(any(word in part.casefold() for word in DERIVED_DIRECTORY_WORDS) for part in dirs):
        return True
    if directory_only:
        return False
    return any(word in path.stem.casefold() for word in DERIVED_STEM_WORDS)


def image_id(path, root):
    relative = path.relative_to(root).as_posix()
    stem = re.sub(r'[\\/:*?"<>|\s]+', '_', path.stem).strip('._') or 'image'
    return f"{stem}_{hashlib.sha256(relative.encode('utf-8')).hexdigest()[:10]}"


def normalized_key(path):
    return str(path).replace('\\', '/').casefold().lstrip('./')


def mask_stem(stem):
    return re.sub(r'(?i)(?:_mask|_label|_labels|_gt)$', '', stem)


def validate_binary_mask(path, size):
    with Image.open(path) as image:
        if image.size != size:
            raise ValueError(f"Manual mask size {image.size} differs from original {size}: {path}")
        values = np.asarray(image)
        if values.ndim != 2:
            raise ValueError(f"Manual masks must be single-channel binary images, not overlays: {path}")
        if image.mode == 'P':
            rgb = np.asarray(image.convert('RGB'))
            if not (np.array_equal(rgb[..., 0], rgb[..., 1]) and np.array_equal(rgb[..., 1], rgb[..., 2])):
                raise ValueError(f"Colored palette mask is not an accepted binary reference: {path}")
        if not set(np.unique(values).tolist()).issubset({0, 1, 255, False, True}):
            raise ValueError(f"Manual mask is not encoded as 0/1 or 0/255: {path}")
        return values.astype(bool)


def json_mask(path, size, foreground_labels=('fiber',), background_labels=(), allow_empty=False):
    data = json.loads(Path(path).read_text(encoding='utf-8-sig'))
    if not isinstance(data.get('shapes'), list):
        raise ValueError(f"Not LabelPaw/LabelMe shapes annotation: {path}")
    width, height = size
    declared = (data.get('imageWidth'), data.get('imageHeight'))
    if any(v is not None for v in declared) and declared != size:
        raise ValueError(f"JSON image dimensions {declared} differ from original {size}: {path}")
    foreground = {v.casefold() for v in foreground_labels}
    background = {v.casefold() for v in background_labels}
    if foreground & background:
        raise ValueError('Foreground and background label lists overlap')
    mask = Image.new('L', size); draw = ImageDraw.Draw(mask)
    labels = Counter(); selected = 0
    for shape in data['shapes']:
        label = str(shape.get('label', '')); labels[label] += 1
        folded = label.casefold()
        if folded not in foreground and folded not in background:
            continue
        value = 255 if folded in foreground else 0
        points = np.asarray(shape.get('points', []), dtype=float)
        if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
            raise ValueError(f"Invalid selected annotation points: {path}")
        kind = shape.get('shape_type') or shape.get('type') or 'polygon'
        xy = [tuple(p) for p in points]
        if kind in {'polygon', 'obb'} and len(xy) >= 3:
            draw.polygon(xy, fill=value)
        elif kind == 'rectangle' and len(xy) == 2:
            (x1,y1),(x2,y2) = xy
            draw.rectangle((min(x1,x2),min(y1,y2),max(x1,x2),max(y1,y2)), fill=value)
        elif kind == 'circle' and len(xy) == 2:
            (cx,cy),(rx,ry) = xy; radius = math.hypot(rx-cx,ry-cy)
            draw.ellipse((cx-radius,cy-radius,cx+radius,cy+radius),fill=value)
        else:
            raise ValueError(f"Selected foreground/background shape {kind!r} cannot define a binary region. Convert it explicitly first: {path}")
        selected += int(value > 0)
    if not selected and not allow_empty:
        raise ValueError(f"No selected foreground shapes in {path}; labels seen={dict(labels)}. Supply --foreground-labels or explicitly allow genuine empty annotations.")
    return np.asarray(mask) > 0, dict(labels)


def annotation_records(root, kind, explicit):
    records = []; ignored = []
    for path in sorted(root.rglob('*')):
        if not path.is_file() or derived(path, root, directory_only=True):
            continue
        relative = path.relative_to(root)
        if path.suffix.lower() == '.json' and kind in {'auto','json'}:
            try:
                content = json.loads(path.read_text(encoding='utf-8-sig'))
            except (ValueError, OSError) as e:
                ignored.append({'path':str(path),'reason':f'invalid JSON: {e}'}); continue
            if not isinstance(content, dict) or not isinstance(content.get('shapes'), list):
                ignored.append({'path':str(path),'reason':'not a manual shapes annotation'}); continue
            aliases = {path.stem.casefold()}
            declared_stem = ''
            if content.get('imagePath'):
                declared_stem=Path(str(content['imagePath']).replace('\\','/')).stem.casefold()
                aliases={declared_stem}
            records.append({'path':path,'kind':'json','key':normalized_key(relative.with_suffix('')),'stems':aliases,'declared_stem':declared_stem})
        elif explicit and kind in {'auto','mask'} and path.suffix.lower() in MASK_EXTENSIONS:
            # Explicitly supplied manual directory is required for raster references.
            if any(word in path.stem.casefold() for word in DERIVED_STEM_WORDS):
                ignored.append({'path':str(path),'reason':'generated-output name, not accepted as manual truth'}); continue
            stem = mask_stem(path.stem)
            key = normalized_key(relative.parent/stem)
            records.append({'path':path,'kind':'mask','key':key,'stems':{stem.casefold()}})
    return records, ignored


def image_root(path, out):
    root = Path(path).resolve()
    if not root.is_dir():
        raise NotADirectoryError(root)
    if is_within(out, root):
        raise ValueError('Output directory must be outside images-root to prevent generated-image feedback')
    return root


def annotation_root(path, default, out):
    explicit = path is not None
    annroot = Path(path).resolve() if explicit else default
    if not annroot.is_dir():
        raise NotADirectoryError(annroot)
    if explicit and is_within(out, annroot):
        raise ValueError('Output directory must be outside annotations-root')
    if explicit and (annroot.name.casefold() in {'outputs','output','results','predictions','pseudo','pseudo_masks','predicted_masks'} or '已训练' in annroot.name):
        raise ValueError('A generated-output directory cannot be declared as manual annotation truth. Supply independently corrected manual references.')
    return annroot, explicit


def scan_raw(root, annotation_subtree=None):
    raw = []
    skipped = []
    for path in sorted(root.rglob('*')):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        if derived(path,root) or (annotation_subtree is not None and is_within(path,annotation_subtree)):
            skipped.append({'path':str(path),'reason':'derived output or annotation subtree'}); continue
        # Conventional mask/GT subfolders within the raw tree are not raw images.
        if any(p.casefold() in {'masks','mask','labels','annotations','gt','ground_truth'} for p in path.relative_to(root).parts[:-1]):
            skipped.append({'path':str(path),'reason':'annotation subfolder'}); continue
        if re.search(r'(?i)(?:_mask|_label|_labels|_gt)$',path.stem):
            skipped.append({'path':str(path),'reason':'mask/GT file name'}); continue
        raw.append(path)
    if not raw:
        raise ValueError(f'No raw images found in {root}')
    return raw, skipped


def collect_rows(root, raw, records, ignored_annotations, out, foreground_labels,
                 background_labels, allow_empty, explicit, fixed_split=None):
    raw_paths=set(raw)
    kept_records=[]
    for rec in records:
        if rec['kind']=='mask' and rec['path'] in raw_paths:
            ignored_annotations.append({'path':str(rec['path']),'reason':'raw image itself cannot also be a manual segmentation mask'})
        else:
            kept_records.append(rec)
    records=kept_records
    by_key=defaultdict(list); by_stem=defaultdict(list)
    for rec in records:
        by_key[rec['key']].append(rec)
        for stem in rec['stems']: by_stem[stem].append(rec)
    stem_counts=Counter(path.stem.casefold() for path in raw)
    rows=[]; used_annotations=set(); all_labels=Counter(); annotation_data={}
    for path in raw:
        relative=path.relative_to(root)
        ident=image_id(path,root)
        if fixed_split is not None:
            ident=f'{fixed_split}_{ident}'
        with Image.open(path) as image:
            rgb=np.asarray(image.convert('RGB')); size=image.size
        pixel_hash=hashlib.sha256(str(rgb.shape).encode()+rgb.tobytes()).hexdigest()
        selected=by_key.get(normalized_key(relative.with_suffix('')),[])
        # If annotations include a conventional masks/annotations folder, its relative
        # root may differ. Only a globally unique raw stem permits this fallback.
        if not selected and by_stem.get(path.stem.casefold()):
            if stem_counts[path.stem.casefold()] != 1:
                raise ValueError(f'Ambiguous annotation stem {path.stem!r} in multiple raw folders; mirror relative directories or rename before preparation')
            selected=by_stem[path.stem.casefold()]
        arrays=[]; sources=[]; kinds=[]
        for rec in selected:
            if rec['kind']=='json':
                if rec.get('declared_stem') and rec['declared_stem']!=path.stem.casefold():
                    raise ValueError(f'Annotation imagePath identifies a different image than the relative file match: {rec["path"]}')
                mask,labels=json_mask(rec['path'],size,foreground_labels,background_labels,allow_empty)
                all_labels.update(labels)
            else:
                mask=validate_binary_mask(rec['path'],size)
                if not mask.any() and not allow_empty:
                    raise ValueError(f'Empty manual mask requires --allow-empty-annotations: {rec["path"]}')
            arrays.append(mask); sources.append(str(rec['path'])); kinds.append(rec['kind'])
            used_annotations.add(str(rec['path']))
        if arrays and any(not np.array_equal(arrays[0],arr) for arr in arrays[1:]):
            raise ValueError(f'Conflicting manual references match {path}: {sources}')
        if fixed_split=='test' and not arrays:
            raise ValueError(f'Test image has no matched manual annotation: {path}')
        mask_path=''
        if arrays:
            mask_path=str(out/'reference_masks'/f'{ident}.png')
            annotation_data[ident]=arrays[0]
        cls=relative.parts[0] if len(relative.parts)>1 else 'unclassified'
        rows.append(dict(image_id=ident,image_path=str(path),mask_path=mask_path,class_name=cls,
            group_id=ident,split=fixed_split or ('test' if arrays else 'train'),um_per_px='',width=size[0],height=size[1],roi_path='',
            group_source='image_only_unverified',group_verified='no',scale_verified='no',
            annotation_source=' | '.join(sources),annotation_provenance=('declared_manual_directory_' if explicit else 'manual_shapes_sidecar_')+'+'.join(kinds) if kinds else '',
            pixel_sha256=pixel_hash,file_sha256=file_digest(path),
            notes='Image-level grouping only; verify physical specimen independence. Evaluation annotations must not select training checkpoints.'))
    unmatched=[str(r['path']) for r in records if str(r['path']) not in used_annotations]
    return rows, annotation_data, all_labels, unmatched


def pixel_groups(rows):
    groups=defaultdict(list)
    for row in rows:
        groups[row['pixel_sha256']].append(row)
    return groups


def legacy_deduplicate(rows, annotation_data):
    duplicates=[]
    for digest,members in pixel_groups(rows).items():
        if len(members)<2: continue
        annotated=[r for r in members if r['mask_path']]
        keep=(annotated or members)[0]
        for other in annotated:
            if not np.array_equal(annotation_data[keep['image_id']],annotation_data[other['image_id']]):
                raise ValueError('Identical raw pixels have conflicting manual references; adjudicate before splitting')
        for member in members:
            if member is keep: continue
            member['split']='excluded'
            member['notes']=f"Exact pixel duplicate of {keep['image_id']}; excluded from training/evaluation"
            duplicates.append({'image_id':member['image_id'],'kept_image_id':keep['image_id'],'pixel_sha256':digest,
                               'had_manual_annotation':bool(member['mask_path'])})
    return duplicates


def publish(out, rows, annotation_data, report):
    # All dataset validation precedes writes. Replace the active manifest only
    # after its referenced masks and supporting files are available.
    out.mkdir(parents=True, exist_ok=True)
    for row in rows:
        if row['image_id'] in annotation_data:
            path=Path(row['mask_path'])
            path.parent.mkdir(exist_ok=True)
            mask=annotation_data[row['image_id']]
            Image.fromarray(mask.astype('uint8')*255).save(path)
    active=[row for row in rows if row['split']!='excluded']
    write_csv(out/'all_images.csv',rows,FIELDS)
    write_csv(out/'train.csv',[r for r in active if r['split']=='train'],FIELDS)
    write_csv(out/'annotated_all.csv',[r for r in active if r['split']=='test'],FIELDS)
    write_csv(out/'excluded_images.csv',[r for r in rows if r['split']=='excluded'],FIELDS)
    (out/'data_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    with tempfile.NamedTemporaryFile(dir=out, prefix='.split_manifest_', suffix='.csv', delete=False) as handle:
        staged=Path(handle.name)
    try:
        write_csv(staged,active,FIELDS)
        os.replace(staged,out/'split_manifest.csv')
    finally:
        staged.unlink(missing_ok=True)
    return active,report


def make_report(rows, labels, foreground_labels, background_labels, duplicates, skipped,
                ignored_annotations, unmatched_annotations, **sources):
    active=[r for r in rows if r['split']!='excluded']
    return dict(**sources,
        raw_image_count=len(rows),active_image_count=len(active),splits=dict(Counter(r['split'] for r in rows)),
        class_counts=dict(Counter(r['class_name'] for r in active)),labels_seen=dict(labels),
        foreground_labels=list(foreground_labels),background_labels=list(background_labels),
        duplicate_exclusions=duplicates,skipped_images=skipped,ignored_annotations=ignored_annotations,
        unmatched_annotations=unmatched_annotations,
        evaluation_annotations_used_for_training=False,
        important='Folder names including labeled do not establish pixel annotation. group_id is image-only unless separately verified; no specimen-independence claim is made.',
        no_evaluation_data_warning='No manually annotated evaluation images found; training can run, real segmentation metrics require explicit manual references.' if not any(r['split']=='test' for r in active) else '')


def prepare(images_root, out_dir, annotations_root=None, foreground_labels=('fiber',),
            background_labels=(), annotation_kind='auto', allow_empty=False):
    out=Path(out_dir).resolve()
    root=image_root(images_root,out)
    annroot,explicit=annotation_root(annotations_root,root,out)
    raw,skipped=scan_raw(root,annroot if explicit and annroot!=root else None)
    records,ignored=annotation_records(annroot,annotation_kind,explicit)
    rows,masks,labels,unmatched=collect_rows(root,raw,records,ignored,out,foreground_labels,
                                          background_labels,allow_empty,explicit)
    duplicates=legacy_deduplicate(rows,masks)
    report=make_report(rows,labels,foreground_labels,background_labels,duplicates,skipped,ignored,
                       unmatched,preparation_mode='annotation_detected',images_root=str(root),
                       annotations_root=str(annroot) if explicit else 'JSON sidecars only')
    return publish(out,rows,masks,report)


def check_training_annotations(root, raw, skipped):
    records,_=annotation_records(root,'json',False)
    if records:
        raise ValueError(f'Training directory contains an annotation sidecar: {records[0]["path"]}')
    for path in raw:
        sidecar=path.with_suffix('.json')
        if sidecar.is_file():
            raise ValueError(f'Training image has a JSON sidecar: {sidecar}')
    for row in skipped:
        if row['reason'] in {'annotation subfolder','mask/GT file name'}:
            raise ValueError(f'Training directory contains a possible manual mask sidecar: {row["path"]}')


def check_presplit_duplicates(rows, masks):
    within_split=[]
    for digest,members in pixel_groups(rows).items():
        if len(members)<2:
            continue
        if len({row['split'] for row in members})>1:
            paths=' | '.join(row['image_path'] for row in members)
            raise ValueError(f'Identical decoded pixels occur in both training and test: {paths}')
        first=members[0]
        if first['split']=='test':
            for other in members[1:]:
                if not np.array_equal(masks[first['image_id']],masks[other['image_id']]):
                    raise ValueError(f'Identical test images have conflicting manual references: {first["image_path"]} | {other["image_path"]}')
        for row in members:
            row['group_id']=first['image_id']
            row['group_source']='identical_pixels_unverified_specimen'
        within_split.append({'split':first['split'],'pixel_sha256':digest,
                             'image_ids':[row['image_id'] for row in members]})
    return within_split


def prepare_presplit(train_images_root, test_images_root, out_dir, annotations_root=None,
                     foreground_labels=('fiber',), background_labels=(), annotation_kind='auto',
                     allow_empty=False):
    out=Path(out_dir).resolve()
    train=image_root(train_images_root,out)
    test=image_root(test_images_root,out)
    if is_within(train,test) or is_within(test,train):
        raise ValueError('Training and test image roots must be separate, non-nested directories')
    annroot,explicit=annotation_root(annotations_root,test,out)
    if explicit and (is_within(annroot,train) or is_within(train,annroot) or is_within(test,annroot)):
        raise ValueError('Supply a separate manual annotation directory, or omit --annotations-root to use test JSON sidecars')
    if not explicit and annotation_kind=='mask':
        raise ValueError('--annotation-kind mask requires a separate --annotations-root in pre-split mode')

    train_raw,train_skipped=scan_raw(train)
    check_training_annotations(train,train_raw,train_skipped)
    test_raw,test_skipped=scan_raw(test,annroot if explicit else None)
    records,ignored=annotation_records(annroot,annotation_kind,explicit)
    train_rows,_,_,_=collect_rows(train,train_raw,[],[],out,foreground_labels,
                                  background_labels,allow_empty,False,fixed_split='train')
    test_rows,masks,labels,unmatched=collect_rows(test,test_raw,records,ignored,out,foreground_labels,
                                                background_labels,allow_empty,explicit,fixed_split='test')
    rows=train_rows+test_rows
    duplicates=check_presplit_duplicates(rows,masks)
    report=make_report(rows,labels,foreground_labels,background_labels,[],train_skipped+test_skipped,
                       ignored,unmatched,preparation_mode='explicit_presplit',train_images_root=str(train),
                       test_images_root=str(test),annotations_root=str(annroot) if explicit else 'test JSON sidecars only',
                       within_split_duplicate_groups=duplicates)
    return publish(out,rows,masks,report)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    source=parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--images-root',help='Legacy route: detect split from annotations')
    source.add_argument('--train-images-root',help='Pre-split route: directory of unlabeled raw training images')
    parser.add_argument('--test-images-root',help='Pre-split route: directory of manually annotated raw test images')
    parser.add_argument('--annotations-root',help='Explicitly declared MANUAL annotation directory; not model outputs')
    parser.add_argument('--out-dir',required=True)
    parser.add_argument('--foreground-labels',nargs='+',default=['fiber'])
    parser.add_argument('--background-labels',nargs='*',default=[])
    parser.add_argument('--annotation-kind',choices=['auto','json','mask'],default='auto')
    parser.add_argument('--allow-empty-annotations',action='store_true',help='Only for genuine manually verified negative images')
    args=parser.parse_args(argv)
    common=dict(out_dir=args.out_dir,annotations_root=args.annotations_root,foreground_labels=args.foreground_labels,
                background_labels=args.background_labels,annotation_kind=args.annotation_kind,allow_empty=args.allow_empty_annotations)
    if args.train_images_root:
        if not args.test_images_root:
            parser.error('--train-images-root requires --test-images-root')
        rows,report=prepare_presplit(args.train_images_root,args.test_images_root,**common)
    else:
        if args.test_images_root:
            parser.error('--test-images-root is used with --train-images-root, not --images-root')
        rows,report=prepare(args.images_root,**common)
    print(json.dumps({'active_images':len(rows),'splits':report['splits'],
                      'manifest':str(Path(args.out_dir).resolve()/'split_manifest.csv'),
                      'warning':report['no_evaluation_data_warning']},ensure_ascii=False,indent=2))

if __name__=='__main__':
    main()
