import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image
try:
    from ..shared import read_manifest,sha,write_csv,write_json
    from ..visualization import save_prediction_panel
except ImportError:
    from shared import read_manifest,sha,write_csv,write_json
    from visualization import save_prediction_panel
from .metrics import evaluate as evaluate_binary_masks, load_mask

def test_fingerprint(manifest, rows):
    inputs=[(row['image_id'], *(sha(row[key]) if row.get(key) else None
                              for key in ('image_path','mask_path','roi_path'))) for row in rows]
    return hashlib.sha256(json.dumps((sha(manifest),inputs),ensure_ascii=False).encode()).hexdigest()

def evaluate(manifest,pred_dir,out_dir,name,seed=13):
    rows=[r for r in read_manifest(manifest) if r['split']=='test']
    if not rows: raise ValueError('Evaluation requires actual manually annotated test images; no metrics will be fabricated')
    out=Path(out_dir)
    fingerprint=test_fingerprint(manifest,rows)
    evaluate_binary_masks(argparse.Namespace(manifest=str(manifest),pred_dir=str(pred_dir),out=str(out),split='test',model=name,
        seed=str(seed),boundary_tolerance=2.,allow_missing=False,bootstrap_seed=2026,bootstrap=2000))
    for r in rows:
        pred=load_mask(Path(pred_dir)/(r['image_id']+'.png')); gt=load_mask(r['mask_path'])
        with Image.open(r['image_path']) as im: image=im.convert('RGB')
        save_prediction_panel(image,pred,out/'figures'/(r['image_id']+'.png'),gt=gt,title=name+' / '+r['image_id'])
    summary=json.loads((out/'summary.json').read_text(encoding='utf-8'))
    if test_fingerprint(manifest,rows)!=fingerprint: raise ValueError('Test images, references or ROI changed during evaluation')
    summary['test_fingerprint']=fingerprint
    summary['per_image_metrics_sha256']=sha(out/'per_image_metrics.csv')
    write_json(out/'summary.json',summary)
    # Filename deliberately says manual: never confuse this with pseudo training metrics.
    write_csv(out/'manual_annotation_metrics.csv',[dict(method=name,seed=seed,n_images=len(rows),**summary['macro_image'])])
    return summary

def aggregate(root,out):
    rows=[]
    for path in sorted(Path(root).glob('*/seed_*/evaluation/summary.json')):
        j=json.loads(path.read_text(encoding='utf-8'))
        rows.append(dict(method=path.parents[2].name,seed=path.parents[1].name,n_images=j['n_images'],
            missing_predictions=j.get('missing_predictions',0),**j['macro_image']))
    if not rows: raise ValueError('No completed manual evaluations found')
    write_csv(Path(out)/'all_runs.csv',rows)
    grouped=[]
    for method in sorted({r['method'] for r in rows}):
        subset=[r for r in rows if r['method']==method]; record={'method':method,'runs':len(subset),'n_images':subset[0]['n_images']}
        for key in ['iou_fg','miou','dice','precision','recall','boundary_f1','hd95_px','assd_px']:
            vals=np.array([r[key] if r[key] is not None else np.nan for r in subset]); vals=vals[np.isfinite(vals)]
            record[key+'_mean']=float(vals.mean()) if len(vals) else ''
            record[key+'_seed_sd']=float(vals.std(ddof=1)) if len(vals)>1 else ''
        grouped.append(record)
    write_csv(Path(out)/'comparison_mean_seed_sd.csv',grouped)
    return grouped

def main():
    p=argparse.ArgumentParser(); s=p.add_subparsers(dest='command',required=True)
    q=s.add_parser('evaluate'); q.add_argument('--manifest',required=True); q.add_argument('--pred-dir',required=True); q.add_argument('--out-dir',required=True); q.add_argument('--name',required=True); q.add_argument('--seed',type=int,default=13)
    q=s.add_parser('aggregate'); q.add_argument('--root',required=True); q.add_argument('--out-dir',required=True)
    a=p.parse_args(); d=vars(a); d.pop('command'); (evaluate if a.command=='evaluate' else aggregate)(**d)
if __name__=='__main__': main()
