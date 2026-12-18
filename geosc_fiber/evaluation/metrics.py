"""Common binary-mask evaluation and paired, group-clustered comparisons.

Outputs proportions (0..1), not percentages. Empty/undefined surface distances
are retained as NA with explicit failure counters, never replaced by zero.
"""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage

def read(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))

def write(path,rows):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    if not rows: raise ValueError('No evaluation rows')
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def load_mask(path):
    a=np.asarray(Image.open(path))
    if a.ndim!=2: raise ValueError(f'Expected single-channel binary mask, not overlay: {path}')
    values=set(np.unique(a).tolist())
    if not values.issubset({0,1,255,False,True}): raise ValueError(f'Non-binary mask: {path}; export threshold explicitly')
    return a>0

def ratio(a,b,empty=1.): return float(a/b) if b else empty

def metrics(pred,gt,roi=None,tolerance=2):
    if pred.shape!=gt.shape: raise ValueError('Prediction shape differs from original reference; no automatic resizing allowed')
    if roi is None: roi=np.ones(gt.shape,bool)
    if roi.shape!=gt.shape or not roi.any(): raise ValueError('Invalid ROI')
    p=pred[roi]; g=gt[roi]
    tp=int((p&g).sum()); fp=int((p&~g).sum()); fn=int((~p&g).sum()); tn=int((~p&~g).sum())
    fg=ratio(tp,tp+fp+fn); bg=ratio(tn,tn+fp+fn)
    # Both empty => precision/recall 1; one-side empty => 0.
    precision=ratio(tp,tp+fp,1. if not g.any() else 0.)
    recall=ratio(tp,tp+fn,1. if not p.any() else 0.)
    valid_boundary=ndimage.binary_erosion(roi,iterations=max(1,int(np.ceil(tolerance))))
    pb=(pred ^ ndimage.binary_erosion(pred))&valid_boundary
    gb=(gt ^ ndimage.binary_erosion(gt))&valid_boundary
    hd95=assd=float('nan')
    if pb.any() and gb.any():
        dp=ndimage.distance_transform_edt(~gb)[pb]; dg=ndimage.distance_transform_edt(~pb)[gb]
        bp=float((dp<=tolerance).mean()); br=float((dg<=tolerance).mean())
        bf=ratio(2*bp*br,bp+br,0.); dist=np.concatenate([dp,dg]); hd95=float(np.quantile(dist,.95)); assd=float(dist.mean())
        surface_status='ok'
    elif not pb.any() and not gb.any(): bf=1.; surface_status='both_empty'
    else: bf=0.; surface_status='one_empty'
    return dict(tp=tp,fp=fp,fn=fn,tn=tn,iou_fg=fg,iou_bg=bg,miou=(fg+bg)/2,
        dice=ratio(2*tp,2*tp+fp+fn),precision=precision,recall=recall,
        pixel_accuracy=ratio(tp+tn,tp+tn+fp+fn),boundary_f1=bf,hd95_px=hd95,assd_px=assd,
        surface_status=surface_status,pred_fg_fraction=float(p.mean()),gt_fg_fraction=float(g.mean()))

def cluster_ci(rows,key,seed=2026,repeats=2000):
    groups={}
    for r in rows:
        v=float(r[key])
        if np.isfinite(v): groups.setdefault(r['group_id'],[]).append(v)
    values=np.array([np.mean(v) for v in groups.values()])
    if not len(values): return {'mean':None,'ci95':None,'groups':0}
    if len(values)<2: return {'mean':float(values.mean()),'ci95':None,'groups':len(values)}
    rng=np.random.default_rng(seed)
    boot=np.array([rng.choice(values,size=len(values),replace=True).mean() for _ in range(repeats)])
    return {'mean':float(values.mean()),'ci95':np.quantile(boot,[.025,.975]).tolist(),'groups':len(values)}

def summarize(rows,seed,repeats):
    result={'n_images':len(rows),'n_groups':len(set(r['group_id'] for r in rows)),
        'estimand':'equal specimen-group means; group clusters are resampling units',
        'macro_image':{},'group_macro_ci':{},'surface_failures':sum(r['surface_status']!='ok' for r in rows)}
    for key in ['iou_fg','iou_bg','miou','dice','precision','recall','boundary_f1','hd95_px','assd_px']:
        v=np.array([float(r[key]) for r in rows]); good=v[np.isfinite(v)]
        result['macro_image'][key]=float(good.mean()) if len(good) else None
        result['group_macro_ci'][key]=cluster_ci(rows,key,seed,repeats)
    totals={k:sum(int(r[k]) for r in rows) for k in ['tp','fp','fn','tn']}
    tp,fp,fn,tn=[totals[k] for k in ['tp','fp','fn','tn']]
    result['pooled_pixels']={**totals,'iou_fg':ratio(tp,tp+fp+fn),'dice':ratio(2*tp,2*tp+fp+fn),
        'miou':(ratio(tp,tp+fp+fn)+ratio(tn,tn+fp+fn))/2}
    return result

def evaluate(a):
    rows=[r for r in read(a.manifest) if r['split']==a.split]
    if not rows: raise ValueError(f'No {a.split} rows')
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True); results=[]
    for r in rows:
        if not r.get('group_id'): raise ValueError('Fill verified group_id first')
        if not r.get('mask_path'): raise ValueError(f"Missing reference mask {r['image_id']}")
        gt=load_mask(r['mask_path']); path=Path(a.pred_dir)/(r['image_id']+'.png')
        # A missing output is a pipeline failure, not an invitation to drop this image.
        pred=load_mask(path) if path.exists() else None
        if pred is None and not a.allow_missing: raise FileNotFoundError(path)
        roi=load_mask(r['roi_path']) if r.get('roi_path') else np.ones(gt.shape,bool)
        m=metrics(pred if pred is not None else np.zeros_like(gt),gt,roi,a.boundary_tolerance)
        results.append(dict(image_id=r['image_id'],class_name=r['class_name'],group_id=r['group_id'],
            model=a.model,seed=a.seed,status='ok' if pred is not None else 'missing_prediction_counted_as_empty',**m))
    write(out/'per_image_metrics.csv',results)
    summary=summarize(results,a.bootstrap_seed,a.bootstrap)
    summary['per_class']={c:summarize([r for r in results if r['class_name']==c],a.bootstrap_seed,a.bootstrap) for c in sorted(set(r['class_name'] for r in results))}
    summary['missing_predictions']=sum(r['status']!='ok' for r in results)
    summary['configuration']=vars(a).copy(); summary['configuration'].pop('func',None)
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print(f"Evaluated {len(results)} images; macro Dice={summary['macro_image']['dice']:.4f}")

def compare(a):
    left=read(a.a); right=read(a.b)
    def index(rows):
        d={}
        for r in rows:
            if r['image_id'] in d: raise ValueError('Use exactly one run per input, or average seeds explicitly first')
            d[r['image_id']]=r
        return d
    x=index(left); y=index(right)
    if x.keys()!=y.keys(): raise ValueError('Paired comparisons require identical image sets')
    differences=[]
    for ident,r in x.items():
        if r['group_id']!=y[ident]['group_id']: raise ValueError('Group mismatch')
        differences.append({'image_id':ident,'group_id':r['group_id'],'delta':float(r[a.metric])-float(y[ident][a.metric])})
    ci=cluster_ci(differences,'delta',a.bootstrap_seed,a.bootstrap)
    Path(a.out).parent.mkdir(parents=True,exist_ok=True)
    Path(a.out).write_text(json.dumps({'metric':a.metric,'direction':'A minus B','group_paired_difference':ci,
        'note':'One prespecified comparison. Report all seed runs separately; do not treat seeds as independent images. CI crossing zero does not demonstrate improvement.'},indent=2),encoding='utf-8')
    print(json.dumps(ci))

def main():
    p=argparse.ArgumentParser(); s=p.add_subparsers(dest='cmd',required=True)
    q=s.add_parser('masks'); q.add_argument('--manifest',required=True); q.add_argument('--pred-dir',required=True)
    q.add_argument('--out',required=True); q.add_argument('--split',default='test'); q.add_argument('--model',required=True)
    q.add_argument('--seed',default='0'); q.add_argument('--boundary-tolerance',type=float,default=2)
    q.add_argument('--allow-missing',action='store_true'); q.set_defaults(func=evaluate)
    q=s.add_parser('compare'); q.add_argument('--a',required=True); q.add_argument('--b',required=True); q.add_argument('--metric',default='dice'); q.add_argument('--out',required=True); q.set_defaults(func=compare)
    for q in s.choices.values(): q.add_argument('--bootstrap',type=int,default=2000); q.add_argument('--bootstrap-seed',type=int,default=2026)
    a=p.parse_args(); a.func(a)
if __name__=='__main__': main()
